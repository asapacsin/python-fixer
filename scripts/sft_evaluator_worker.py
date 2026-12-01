"""Forced-command entry point for the isolated CPU validation evaluator.

Install this script and its fixed data, policy, scorer, and package tree in the
CPU guest. Example authorized_keys entry (replace both values):

  command="/var/lib/python-fixer-worker/venv/bin/python /opt/python-fixer-sft-evaluator/scripts/sft_evaluator_worker.py --data /var/lib/python-fixer-sft-evaluator/inputs/validation.jsonl --policy /opt/python-fixer-sft-evaluator/configs/sandbox-validation-extended.json --scorer /opt/python-fixer-sft-evaluator/scripts/score_sft_continuation.py --code-root /opt/python-fixer-sft-evaluator --state-dir /var/lib/python-fixer-sft-evaluator --worker-id cpu-evaluator-qemu-1",restrict,no-user-rc ssh-ed25519 AAAA... training-evaluator

The forced command rejects SSH_ORIGINAL_COMMAND. The key grants no shell,
forwarding, PTY, or arbitrary path/command access. Keep the reverse tunnel
bound to loopback on the training node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

VALIDATION_SHA256 = "2b8b2a47ac3686d826ab8b764415cc163efe9b584e02853f4269fadd5c6e8c60"
PROMPT_EXPORT_SHA256 = "37d3ec290fdb4a368a9c1a5145da9096d87ea5b701217da7005fd1f8698bd511"
ORDERED_IDS_SHA256 = "5ee27000ad481892238942786b4f21bc7c537c45e75e3cdece4e16d0c9885022"
PROMPT_TEMPLATE_SHA256 = "1024946cb33f9cfa8675ad1ce45c4333867f6cf459dfd91d48f74f2bf00d5a66"
POLICY_SHA256 = "ef57d86418574c34a58413d6986cc9d0b5e81aa08d4d0fe6a1f4ffddcec4c435"
IMAGE_DIGEST = "python@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PARENT_ADAPTER_SHA256 = {
    17: "a9e7892efa7f3a74a4b32eee9375beed66ced49d9af9e8f314c7ca7438710b90",
    29: "1a0f1ed012e0be7ce1dbf9f2645f1276f40dc9329afe88dcbeec8b2f39cef7db",
    43: "a2f4366743eb30e4f8e0e8034692012aab1149d20ad84966c11eb74ee6a27bfd",
}
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_CANDIDATE_BYTES = 3 * 1024 * 1024
MAX_COMPLETION_BYTES = 128 * 1024
REQUEST_KEYS = {
    "schema_version", "request_id", "evaluation_run_id", "mode", "training_run_id",
    "parent_evaluation_run_id", "seed", "step", "worker_id", "split",
    "dataset_sha256", "prompt_export_sha256", "prompt_template_sha256",
    "ordered_problem_ids_sha256", "candidate_file_sha256", "adapter_sha256",
    "model_revision", "tokenizer_sha256", "candidate_jsonl",
}
CANDIDATE_KEYS = {
    "problem_id", "completion", "candidate_sha256", "generated_tokens",
    "generation_ms", "finish_reason",
}
ALLOWED_STATUSES = {
    "OK", "TIMEOUT", "RESOURCE_LIMIT", "COMPILE_ERROR", "INVALID_OUTPUT",
    "POLICY_VIOLATION",
}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
WORKER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json_loads(value: str):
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


def canonical_validation_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError("validation file contains bare carriage returns")
    return sha256_bytes(raw.replace(b"\r\n", b"\n"))


def ordered_ids_sha256(ids: list[str]) -> str:
    payload = "\n".join(ids).encode("utf-8")
    return sha256_bytes(payload)


def _require_sha(value: object, label: str) -> None:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest")


def _require_run_id(value: object, label: str) -> None:
    if not isinstance(value, str) or not RUN_ID_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"{label} is invalid")


def parse_request(raw: bytes, *, worker_id: str, expected_ids: list[str]) -> tuple[dict, bytes]:
    """Parse strict bounded request and return metadata plus validated candidate JSONL."""
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("request exceeds the size limit")
    try:
        request = _strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("request must be UTF-8 JSON") from exc
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        raise ValueError("request fields do not match the strict protocol schema")
    if request["schema_version"] != 1 or request["split"] != "validation":
        raise ValueError("unsupported request version or split")
    if request["mode"] not in {"parent", "continuation"}:
        raise ValueError("mode must be parent or continuation")
    if type(request["seed"]) is not int or request["seed"] not in {17, 29, 43}:
        raise ValueError("seed must be one of the frozen seeds")
    if type(request["step"]) is not int or request["step"] < 0:
        raise ValueError("step must be a nonnegative integer")
    if request["mode"] == "parent" and request["step"] != 0:
        raise ValueError("parent evaluation must use step zero")
    if request["mode"] == "continuation" and request["step"] < 1:
        raise ValueError("continuation evaluation must use a positive step")
    if request["worker_id"] != worker_id or not WORKER_ID_RE.fullmatch(worker_id):
        raise ValueError("worker identity mismatch")
    for key in ("request_id", "evaluation_run_id"):
        try:
            uuid.UUID(request[key])
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{key} must be a UUID") from exc
    _require_run_id(request["training_run_id"], "training_run_id")
    if request["mode"] == "continuation":
        try:
            uuid.UUID(request["parent_evaluation_run_id"])
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("continuation requires a parent evaluation UUID") from exc
    elif request["parent_evaluation_run_id"] is not None:
        raise ValueError("parent evaluation cannot reference another parent evaluation")
    for key in (
        "dataset_sha256", "prompt_export_sha256", "prompt_template_sha256",
        "ordered_problem_ids_sha256", "candidate_file_sha256", "adapter_sha256",
        "tokenizer_sha256",
    ):
        _require_sha(request[key], key)
    if request["dataset_sha256"] != VALIDATION_SHA256:
        raise ValueError("validation dataset hash is not the frozen dataset")
    if request["prompt_export_sha256"] != PROMPT_EXPORT_SHA256:
        raise ValueError("prompt-export hash is not frozen")
    if request["prompt_template_sha256"] != PROMPT_TEMPLATE_SHA256:
        raise ValueError("prompt-template hash is not frozen")
    if request["ordered_problem_ids_sha256"] != ORDERED_IDS_SHA256:
        raise ValueError("ordered problem IDs hash is not frozen")
    if request["model_revision"] != MODEL_REVISION or request["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("model revision or tokenizer hash is not frozen")
    if request["mode"] == "parent" and request["adapter_sha256"] != PARENT_ADAPTER_SHA256[request["seed"]]:
        raise ValueError("parent adapter hash does not match the frozen seed adapter")
    candidate_raw = request["candidate_jsonl"]
    if not isinstance(candidate_raw, str):
        raise ValueError("candidate_jsonl must be a string")
    candidate_bytes = candidate_raw.encode("utf-8")
    if len(candidate_bytes) > MAX_CANDIDATE_BYTES:
        raise ValueError("candidate payload exceeds the size limit")
    if b"\r" in candidate_bytes:
        raise ValueError("candidate JSONL must use LF line endings")
    if sha256_bytes(candidate_bytes) != request["candidate_file_sha256"]:
        raise ValueError("candidate-file SHA-256 mismatch")
    lines = candidate_raw.splitlines()
    if len(lines) != 32 or not candidate_raw.endswith("\n"):
        raise ValueError("candidate JSONL must contain exactly 32 lines and a trailing LF")
    candidates = []
    for line in lines:
        try:
            row = _strict_json_loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("candidate JSONL contains invalid JSON") from exc
        if not isinstance(row, dict) or set(row) != CANDIDATE_KEYS:
            raise ValueError("candidate fields do not match the strict schema")
        if not isinstance(row["problem_id"], str) or not isinstance(row["completion"], str):
            raise ValueError("candidate ID and completion must be strings")
        if len(row["completion"].encode("utf-8")) > MAX_COMPLETION_BYTES:
            raise ValueError("candidate completion exceeds the size limit")
        _require_sha(row["candidate_sha256"], "candidate_sha256")
        if sha256_bytes(row["completion"].encode("utf-8")) != row["candidate_sha256"]:
            raise ValueError("candidate completion hash mismatch")
        if type(row["generated_tokens"]) is not int or not 0 <= row["generated_tokens"] <= 512:
            raise ValueError("generated_tokens is out of range")
        if (type(row["generation_ms"]) not in {int, float}
                or not math.isfinite(row["generation_ms"]) or row["generation_ms"] < 0):
            raise ValueError("generation_ms is invalid")
        if row["finish_reason"] != "eos_or_length":
            raise ValueError("unexpected generation finish reason")
        candidates.append(row)
    if [row["problem_id"] for row in candidates] != expected_ids:
        raise ValueError("candidate IDs are missing, duplicated, or out of order")
    return request, candidate_bytes


def validate_report(report: dict, request: dict, *, worker_id: str) -> dict:
    """Build the aggregate-only wire response from a detailed scorer report."""
    if report.get("split") != "validation" or report.get("problems") != 32:
        raise ValueError("scorer report does not cover the full validation split")
    details = report.get("results")
    if not isinstance(details, list) or len(details) != 32:
        raise ValueError("scorer report is missing its 32 detailed outcomes")
    statuses = [row.get("status") for row in details]
    if any(status not in ALLOWED_STATUSES for status in statuses):
        raise ValueError("scorer report contains an unclassified failure")
    solved = sum(row.get("solved") is True for row in details)
    if report.get("solved") != solved:
        raise ValueError("scorer aggregate disagrees with detailed outcomes")
    failures: dict[str, int] = {}
    for status in statuses:
        failures[status] = failures.get(status, 0) + 1
    improved = regressed = 0
    return {
        "schema_version": 1,
        "evidence_kind": "EXPLORATORY_SFT_CONTINUATION_GREEDY_VALIDATION_AGGREGATE",
        "evaluation_run_id": request["evaluation_run_id"],
        "request_id": request["request_id"],
        "split": "validation",
        "seed": request["seed"],
        "step": request["step"],
        "evaluator_worker_id": worker_id,
        "evaluator_worker_role": "cpu-evaluator",
        "problems": 32,
        "solved": solved,
        "pass_at_1": solved / 32,
        "dataset_sha256": report["dataset_sha256"],
        "prompt_export_sha256": request["prompt_export_sha256"],
        "prompt_template_sha256": request["prompt_template_sha256"],
        "ordered_problem_ids_sha256": request["ordered_problem_ids_sha256"],
        "candidate_file_sha256": request["candidate_file_sha256"],
        "detail_report_sha256": "0" * 64,
        "adapter_sha256": request["adapter_sha256"],
        "training_run_id": request["training_run_id"],
        "model_revision": request["model_revision"],
        "tokenizer_sha256": request["tokenizer_sha256"],
        "policy_sha256": report["policy_sha256"],
        "image_digest": report["image_digest"],
        "wall_timeout_seconds": 60,
        "cpu_timeout_seconds": 30,
        "failure_counts_by_status": failures,
        "improved_problems": improved,
        "regressed_problems": regressed,
    }


def _load_validation_ids(path: Path) -> list[str]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 32 or any(row.get("split") != "validation" for row in rows):
        raise ValueError("fixed evaluator data must contain exactly 32 validation rows")
    ids = [row.get("problem_id") for row in rows]
    if any(not isinstance(value, str) for value in ids) or len(set(ids)) != 32:
        raise ValueError("validation problem IDs must be unique strings")
    if ordered_ids_sha256(ids) != ORDERED_IDS_SHA256:
        raise ValueError("validation problem ID ordering does not match the frozen export")
    return ids


def _atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _comparison_counts(details: list[dict], parent_details: list[dict]) -> tuple[int, int]:
    current = {row["problem_id"]: row.get("solved") is True for row in details}
    parent = {row["problem_id"]: row.get("solved") is True for row in parent_details}
    if current.keys() != parent.keys() or len(current) != 32:
        raise ValueError("parent comparison does not cover the same validation IDs")
    return (
        sum(current[key] and not parent[key] for key in current),
        sum(parent[key] and not current[key] for key in current),
    )


def run_worker(args) -> dict:
    if os.environ.get("SSH_ORIGINAL_COMMAND", ""):
        raise ValueError("arbitrary SSH commands are forbidden")
    worker_id = args.worker_id
    expected_ids = _load_validation_ids(args.data)
    if canonical_validation_sha256(args.data) != VALIDATION_SHA256:
        raise ValueError("fixed evaluator validation bytes do not match the frozen split")
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    request, candidate_bytes = parse_request(raw, worker_id=worker_id, expected_ids=expected_ids)
    if request["request_id"] in {".", ".."}:
        raise ValueError("invalid request ID")
    request_mark = args.state_dir / "requests" / f"{request['request_id']}.json"
    request_mark.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create is an atomic replay guard even if two requests race.
    with request_mark.open("x", encoding="ascii") as marker:
        marker.write(request["evaluation_run_id"] + "\n")
    run_dir = args.state_dir / "runs" / request["evaluation_run_id"]
    run_dir.mkdir(parents=True, exist_ok=False)
    candidates_path = run_dir / "candidates.jsonl"
    candidates_path.write_bytes(candidate_bytes)
    detail_path = run_dir / "detail-report.json"
    command = [
        sys.executable, str(args.scorer), "--data", str(args.data),
        "--candidates", str(candidates_path), "--policy", str(args.policy),
        "--output", str(detail_path), "--seed", str(request["seed"]),
        "--step", str(request["step"]), "--worker-id", worker_id,
    ]
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(args.state_dir),
        "PYTHONPATH": str(args.code_root / "src"),
        "PYTHON_FIXER_WORKER_ROLE": "cpu-evaluator",
        "PYTHON_FIXER_WORKER_ID": worker_id,
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    result = subprocess.run(
        command, cwd=args.code_root, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode:
        detail_path.unlink(missing_ok=True)
        # Do not return scorer logs or any candidate-derived details over SSH.
        raise RuntimeError(f"scorer failed with exit code {result.returncode}")
    report = json.loads(detail_path.read_text(encoding="utf-8"))
    if (report.get("policy_sha256") != POLICY_SHA256
            or report.get("image_digest") != IMAGE_DIGEST
            or report.get("wall_timeout_seconds") != 60
            or report.get("cpu_timeout_seconds") != 30
            or report.get("candidate_file_sha256") != request["candidate_file_sha256"]
            or report.get("seed") != request["seed"]
            or report.get("step") != request["step"]
            or report.get("evaluator_worker_id") != worker_id
            or report.get("evaluator_worker_role") != "cpu-evaluator"):
        raise ValueError("scorer did not use the frozen 60s/30s evaluator policy")
    if report.get("dataset_sha256") != VALIDATION_SHA256:
        raise ValueError("scorer report has wrong dataset provenance")
    outcomes = report.get("results")
    if (not isinstance(outcomes, list) or len(outcomes) != 32
            or [row.get("problem_id") for row in outcomes] != expected_ids
            or any(type(row.get("solved")) is not bool for row in outcomes)):
        raise ValueError("scorer report does not preserve the fixed 32-problem order")
    report.update({
        "evaluation_run_id": request["evaluation_run_id"],
        "request_id": request["request_id"],
        "training_run_id": request["training_run_id"],
        "adapter_sha256": request["adapter_sha256"],
        "model_revision": request["model_revision"],
        "tokenizer_sha256": request["tokenizer_sha256"],
        "prompt_export_sha256": request["prompt_export_sha256"],
        "prompt_template_sha256": request["prompt_template_sha256"],
        "ordered_problem_ids_sha256": request["ordered_problem_ids_sha256"],
    })
    _atomic_json(detail_path, report)
    parent_detail = None
    if request["mode"] == "parent":
        parent_copy = args.state_dir / "parents" / f"seed-{request['seed']}-{request['training_run_id']}.json"
        parent_copy.parent.mkdir(parents=True, exist_ok=True)
        if parent_copy.exists():
            raise ValueError("parent baseline already exists for this training run")
        _atomic_json(parent_copy, report)
    else:
        parent_path = args.state_dir / "runs" / request["parent_evaluation_run_id"] / "detail-report.json"
        if not parent_path.is_file():
            raise ValueError("referenced parent detail report is unavailable")
        parent_detail = json.loads(parent_path.read_text(encoding="utf-8"))
        if (parent_detail.get("seed") != request["seed"]
                or parent_detail.get("training_run_id") != request["training_run_id"]
                or parent_detail.get("adapter_sha256") != PARENT_ADAPTER_SHA256[request["seed"]]
                or parent_detail.get("evaluation_run_id") != request["parent_evaluation_run_id"]
                or parent_detail.get("split") != "validation"
                or parent_detail.get("policy_sha256") != POLICY_SHA256
                or parent_detail.get("dataset_sha256") != VALIDATION_SHA256):
            raise ValueError("parent detail report lineage mismatch")
    aggregate = validate_report(report, request, worker_id=worker_id)
    if parent_detail is not None:
        aggregate["improved_problems"], aggregate["regressed_problems"] = _comparison_counts(
            report["results"], parent_detail["results"]
        )
    aggregate["detail_report_sha256"] = sha256_bytes(detail_path.read_bytes())
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--worker-id", required=True)
    args = parser.parse_args()
    try:
        aggregate = run_worker(args)
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(aggregate, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
