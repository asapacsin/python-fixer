"""Generate and submit one SFT continuation evaluation to the CPU guest.

This client sends candidate completions and provenance metadata only. It never
transfers validation references, tests, or per-problem outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

import sft_evaluator_worker as protocol

ROOT = Path(__file__).resolve().parents[1]
PROMPT_FIELDS = {"split", "problem_id", "behavior", "signature", "buggy_code"}
AGGREGATE_KEYS = {
    "schema_version", "evidence_kind", "evaluation_run_id", "request_id", "split",
    "seed", "step", "evaluator_worker_id", "evaluator_worker_role", "problems",
    "solved", "pass_at_1", "dataset_sha256", "prompt_export_sha256",
    "prompt_template_sha256", "ordered_problem_ids_sha256", "candidate_file_sha256",
    "detail_report_sha256", "adapter_sha256", "training_run_id", "model_revision",
    "tokenizer_sha256", "policy_sha256", "image_digest", "wall_timeout_seconds",
    "cpu_timeout_seconds", "failure_counts_by_status", "improved_problems",
    "regressed_problems",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict_json_loads(value: str):
    def reject_duplicates(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = item
        return result

    def reject_constant(value):
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(value, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: Path) -> str:
    """Hash adapter files as a canonical path/hash manifest."""
    entries = []
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        entries.append({
            "path": item.relative_to(path).as_posix(),
            "sha256": sha256_file(item),
        })
    if not entries:
        raise ValueError(f"adapter directory is empty: {path}")
    payload = (json.dumps(entries, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    return sha256_bytes(payload)


def verify_prompt_export(path: Path) -> tuple[str, list[str]]:
    raw = path.read_bytes()
    if sha256_bytes(raw) != protocol.PROMPT_EXPORT_SHA256:
        raise ValueError("prompt export content hash differs from frozen allowlisted export")
    if not raw.endswith(b"\n") or b"\r" in raw:
        raise ValueError("prompt export must be LF JSONL with a trailing LF")
    rows = []
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != PROMPT_FIELDS:
            raise ValueError("prompt export contains an unexpected field or row shape")
        if row["split"] != "validation" or not isinstance(row["problem_id"], str):
            raise ValueError("prompt export must contain validation rows with string IDs")
        rows.append(row)
    ids = [row["problem_id"] for row in rows]
    if len(rows) != 32 or len(set(ids)) != 32:
        raise ValueError("prompt export must contain exactly 32 unique rows")
    if protocol.ordered_ids_sha256(ids) != protocol.ORDERED_IDS_SHA256:
        raise ValueError("prompt export problem ID order differs from frozen ordering")
    return sha256_bytes(raw), ids


def validate_aggregate(raw: bytes, *, request: dict, worker_id: str) -> dict:
    if len(raw) > 64 * 1024:
        raise ValueError("evaluator response exceeds the size limit")
    try:
        report = strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("evaluator response is not UTF-8 JSON") from exc
    if not isinstance(report, dict) or set(report) != AGGREGATE_KEYS:
        raise ValueError("evaluator response does not match aggregate-only schema")
    if (report["schema_version"] != 1
            or report["evidence_kind"] != "EXPLORATORY_SFT_CONTINUATION_GREEDY_VALIDATION_AGGREGATE"
            or report["split"] != "validation"
            or report["problems"] != 32
            or report["evaluator_worker_role"] != "cpu-evaluator"
            or report["evaluator_worker_id"] != worker_id
            or report["evaluation_run_id"] != request["evaluation_run_id"]
            or report["request_id"] != request["request_id"]
            or report["seed"] != request["seed"] or report["step"] != request["step"]):
        raise ValueError("evaluator response identity or coverage does not match request")
    expected = {
        "dataset_sha256": protocol.VALIDATION_SHA256,
        "prompt_export_sha256": request["prompt_export_sha256"],
        "prompt_template_sha256": request["prompt_template_sha256"],
        "ordered_problem_ids_sha256": request["ordered_problem_ids_sha256"],
        "candidate_file_sha256": request["candidate_file_sha256"],
        "adapter_sha256": request["adapter_sha256"],
        "training_run_id": request["training_run_id"],
        "model_revision": request["model_revision"],
        "tokenizer_sha256": request["tokenizer_sha256"],
        "policy_sha256": protocol.POLICY_SHA256,
        "image_digest": protocol.IMAGE_DIGEST,
        "wall_timeout_seconds": 60,
        "cpu_timeout_seconds": 30,
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("evaluator response provenance does not match frozen inputs")
    for key in ("detail_report_sha256",):
        if not isinstance(report[key], str) or len(report[key]) != 64 or any(
            char not in "0123456789abcdef" for char in report[key]
        ):
            raise ValueError(f"evaluator response has invalid {key}")
    solved = report["solved"]
    if type(solved) is not int or not 0 <= solved <= 32:
        raise ValueError("solved must be an integer from 0 through 32")
    if (type(report["pass_at_1"]) not in {int, float}
            or not math.isfinite(report["pass_at_1"])
            or report["pass_at_1"] != solved / 32):
        raise ValueError("pass_at_1 does not match solved count")
    counts = report["failure_counts_by_status"]
    if (not isinstance(counts, dict) or not counts
            or set(counts) - protocol.ALLOWED_STATUSES
            or any(type(value) is not int or value < 0
                                            for value in counts.values())
            or sum(counts.values()) != 32):
        raise ValueError("failure counts must cover exactly 32 validation cases")
    for key in ("improved_problems", "regressed_problems"):
        if type(report[key]) is not int or not 0 <= report[key] <= 32:
            raise ValueError(f"{key} must be an integer from 0 through 32")
    return report


def build_ssh_command(*, user: str, port: int, key: Path, known_hosts: Path) -> list[str]:
    if not key.is_file() or not known_hosts.is_file():
        raise ValueError("SSH private key and pinned known-hosts file must exist")
    if port != 12222:
        raise ValueError("remote evaluator is restricted to the loopback reverse-tunnel port 12222")
    if not user or any(ch.isspace() for ch in user) or "@" in user:
        raise ValueError("invalid SSH account")
    return [
        "ssh", "-T", "-p", str(port), "-i", str(key),
        "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ClearAllForwardings=yes",
        "-o", "RequestTTY=no",
        f"{user}@127.0.0.1",
    ]


def run(args) -> dict:
    prompt_hash, prompt_ids = verify_prompt_export(args.prompt_data)
    if args.seed not in {17, 29, 43} or args.step < 0:
        raise ValueError("seed or step is outside the frozen protocol")
    mode = "parent" if args.step == 0 else "continuation"
    if mode == "continuation" and not args.parent_evaluation_run_id:
        raise ValueError("continuation requires --parent-evaluation-run-id from the parent aggregate")
    if mode == "parent" and args.parent_evaluation_run_id:
        raise ValueError("parent evaluation cannot name a previous parent evaluation")
    if not args.run_id or not protocol.RUN_ID_RE.fullmatch(args.run_id) or args.run_id in {".", ".."}:
        raise ValueError("run ID must be a safe manifest identifier")
    if args.parent_evaluation_run_id:
        try:
            uuid.UUID(args.parent_evaluation_run_id)
        except ValueError as exc:
            raise ValueError("parent evaluation run ID must be a UUID") from exc
    if args.model_revision != protocol.MODEL_REVISION:
        raise ValueError("model revision differs from the frozen evaluator protocol")
    if not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("model and adapter must be existing local directories")
    tokenizer_path = args.model / "tokenizer.json"
    weight_path = args.adapter / "adapter_model.safetensors"
    if not tokenizer_path.is_file() or not weight_path.is_file():
        raise ValueError("pinned tokenizer.json and adapter_model.safetensors are required")
    adapter_sha = sha256_file(weight_path)
    tokenizer_sha = sha256_file(tokenizer_path)
    if tokenizer_sha != protocol.TOKENIZER_SHA256:
        raise ValueError("tokenizer file hash differs from the frozen protocol")
    if args.candidates.exists():
        raise FileExistsError(f"refusing to overwrite candidate file: {args.candidates}")
    args.candidates.parent.mkdir(parents=True, exist_ok=True)
    generator = [
        sys.executable, str(ROOT / "scripts/generate_sft_continuation.py"),
        "--model", str(args.model), "--adapter", str(args.adapter),
        "--data", str(args.prompt_data), "--output", str(args.candidates),
    ]
    subprocess.run(generator, cwd=ROOT, check=True)
    candidate_bytes = args.candidates.read_bytes()
    candidate_hash = sha256_bytes(candidate_bytes)
    # The guest independently rechecks content hashes and exact ordering.
    candidate_rows = [json.loads(line) for line in candidate_bytes.decode("utf-8").splitlines()]
    if [row.get("problem_id") for row in candidate_rows] != prompt_ids:
        raise ValueError("generated candidates do not match prompt-export ID order")
    request = {
        "schema_version": 1,
        "request_id": str(uuid.uuid4()),
        "evaluation_run_id": str(uuid.uuid4()),
        "mode": mode,
        "training_run_id": args.run_id,
        "parent_evaluation_run_id": args.parent_evaluation_run_id,
        "seed": args.seed,
        "step": args.step,
        "worker_id": args.worker_id,
        "split": "validation",
        "dataset_sha256": protocol.VALIDATION_SHA256,
        "prompt_export_sha256": prompt_hash,
        "prompt_template_sha256": protocol.PROMPT_TEMPLATE_SHA256,
        "ordered_problem_ids_sha256": protocol.ORDERED_IDS_SHA256,
        "candidate_file_sha256": candidate_hash,
        "adapter_sha256": adapter_sha,
        "model_revision": args.model_revision,
        "tokenizer_sha256": tokenizer_sha,
        "candidate_jsonl": candidate_bytes.decode("utf-8"),
    }
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > protocol.MAX_REQUEST_BYTES:
        raise ValueError("generated evaluator request exceeds the fixed transport size limit")
    command = build_ssh_command(
        user=args.user, port=args.port, key=args.ssh_key, known_hosts=args.known_hosts
    )
    result = subprocess.run(
        command, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=args.ssh_timeout_seconds, check=False,
    )
    if result.returncode:
        # Keep stderr out of run records; it may include infrastructure paths.
        raise RuntimeError(f"remote evaluator SSH failed with exit code {result.returncode}")
    aggregate = validate_aggregate(result.stdout, request=request, worker_id=args.worker_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evaluator aggregate: {args.output}")
    temporary = args.output.with_suffix(args.output.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--prompt-data", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(17, 29, 43))
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--parent-evaluation-run-id", default=None)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--model-revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--known-hosts", type=Path, required=True)
    parser.add_argument("--user", default="ubuntu")
    parser.add_argument("--port", type=int, default=12222)
    parser.add_argument("--ssh-timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        print(f"remote evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
