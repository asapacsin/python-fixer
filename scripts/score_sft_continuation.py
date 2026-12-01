"""Score one SFT continuation checkpoint on the frozen validation split.

Run only on the isolated CPU worker. Candidate source is parsed, then executed
only through the configured gVisor sandbox.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from python_fixer.evaluation.extraction import extract_module
from python_fixer.sandbox.docker import DockerSandbox
from python_fixer.sandbox.gateway import execute_suite
from python_fixer.sandbox.policy import Policy


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def canonical_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError(f"unexpected bare carriage return in validation data: {path}")
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--worker-id", required=True)
    args = parser.parse_args()

    if (os.environ.get("PYTHON_FIXER_WORKER_ROLE") != "cpu-evaluator"
            or os.environ.get("PYTHON_FIXER_WORKER_ID") != args.worker_id
            or torch.cuda.is_available()):
        raise RuntimeError("scoring must run on the configured CPU-only evaluator worker")

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite evaluation report: {args.output}")
    rows = read_jsonl(args.data)
    if canonical_sha256(args.data) != "2b8b2a47ac3686d826ab8b764415cc163efe9b584e02853f4269fadd5c6e8c60":
        raise ValueError("validation data does not match the frozen v9 bytes after CRLF normalization")
    candidates = read_jsonl(args.candidates)
    if len(rows) != 32 or any(row.get("split") != "validation" for row in rows):
        raise ValueError("expected exactly 32 validation rows")
    expected_ids = [row["problem_id"] for row in rows]
    candidate_ids = [candidate.get("problem_id") for candidate in candidates]
    if len(set(expected_ids)) != 32 or candidate_ids != expected_ids:
        raise ValueError("candidate grid must match validation problem IDs and order exactly")

    sandbox = DockerSandbox(Policy.load(args.policy))
    sandbox.available()
    details = []
    for row, candidate in zip(rows, candidates):
        completion = candidate.get("completion")
        if not isinstance(completion, str):
            raise ValueError(f"candidate completion missing for {row['problem_id']}")
        candidate_hash = hashlib.sha256(completion.encode("utf-8")).hexdigest()
        if candidate.get("candidate_sha256") != candidate_hash:
            raise ValueError(f"candidate hash mismatch for {row['problem_id']}")
        extracted = extract_module(completion)
        if extracted.status != "VALID":
            outcome = {"status": "INVALID_OUTPUT", "solved": False,
                       "reason": extracted.reason, "passed_tests": 0,
                       "total_tests": len(row["tests"])}
        else:
            suite = execute_suite(sandbox, row, extracted.module.decode("utf-8"))
            if suite["status"] in {"INTERNAL_ERROR", "SANDBOX_UNAVAILABLE", "INFRASTRUCTURE_ERROR"}:
                raise RuntimeError(f"sandbox infrastructure failed for {row['problem_id']}: {suite['status']}")
            if suite["status"] not in {
                "OK", "TIMEOUT", "RESOURCE_LIMIT", "COMPILE_ERROR",
                "INVALID_OUTPUT", "POLICY_VIOLATION",
            }:
                raise RuntimeError(f"unclassified evaluator status for {row['problem_id']}: {suite['status']}")
            passed = len(suite.get("passed_ids", []))
            outcome = {
                "status": suite["status"],
                "solved": suite["status"] == "OK" and passed == len(row["tests"]),
                "passed_tests": passed,
                "total_tests": len(row["tests"]),
            }
        details.append({"problem_id": row["problem_id"], **outcome,
                        "candidate_sha256": candidate_hash,
                        "generation_ms": candidate.get("generation_ms"),
                        "generated_tokens": candidate.get("generated_tokens")})
        print(row["problem_id"], outcome["status"], outcome["solved"], flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    solved = sum(item["solved"] for item in details)
    report = {
        "evidence_kind": "EXPLORATORY_SFT_CONTINUATION_GREEDY_VALIDATION",
        "split": "validation",
        "seed": args.seed,
        "step": args.step,
        "evaluator_worker_id": args.worker_id,
        "evaluator_worker_role": "cpu-evaluator",
        "problems": len(rows),
        "solved": solved,
        "pass_at_1": solved / len(rows),
        "dataset_sha256": canonical_sha256(args.data),
        "dataset_raw_file_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "candidate_file_sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
        "policy_sha256": sandbox.policy.sha256,
        "image_digest": sandbox.policy.image,
        "wall_timeout_seconds": sandbox.policy.wall_seconds,
        "cpu_timeout_seconds": sandbox.policy.cpu_seconds,
        "results": details,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
