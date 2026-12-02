"""Local GRPO scoring through the repository's gVisor sandbox."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from pathlib import Path

from python_fixer.common import strict_loads
from python_fixer.data.models import load_problems, validate_problem
from python_fixer.evaluation.extraction import extract_module
from python_fixer.rewards import behavior_reward
from python_fixer.sandbox.docker import DockerSandbox
from python_fixer.sandbox.gateway import Gateway, execute_suite
from python_fixer.sandbox.policy import Policy

from scripts.export_sft_validation_prompts import (
    FIELDS as PROMPT_FIELDS,
    FULL_VALIDATION_SHA256,
    ORDERED_PROBLEM_IDS_SHA256,
    PROMPT_EXPORT_SHA256,
    PROMPT_TEMPLATE_SHA256,
    canonical_jsonl,
    normalized_file_sha256,
    parse_prompt_export,
)

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"OK", "TIMEOUT", "RESOURCE_LIMIT", "COMPILE_ERROR", "INVALID_OUTPUT", "POLICY_VIOLATION"}
_SFT_PROTOCOL = json.loads(
    (ROOT / "configs/sft-validation-continuation.json").read_text(encoding="utf-8")
)


class LocalTrainScorer:
    """Callable `(problem_id, source) -> (reward, trusted outcome)` for GRPO."""

    def __init__(self, rows: list[dict], policy_path: Path, concurrency: int = 1):
        self.sandbox = DockerSandbox(Policy.load(policy_path))
        self.sandbox.available()  # Fail closed; never fall back to host execution.
        self.gateway = Gateway(self.sandbox, rows, suite_role="train_reward", concurrency=concurrency)
        self.run_id = "grpo-local-" + str(uuid.uuid4())

    def __call__(self, problem_id: str, source: str) -> tuple[float, dict]:
        request_id = str(uuid.uuid4())
        candidate_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        outcome = self.gateway.handle({
            "schema_version": 1,
            "request_id": request_id,
            "run_id": self.run_id,
            "problem_id": problem_id,
            "candidate_sha256": candidate_hash,
            "candidate_source": source,
            "suite_role": "train_reward",
            "limits_profile": "python-pure-v1",
        })
        row = self.gateway.rows[problem_id]
        reward = behavior_reward(outcome, expected_bindings={
            "request_id": request_id,
            "candidate_sha256": candidate_hash,
            "suite_sha256": row["test_suite_sha256"],
            "image_digest": self.sandbox.policy.image,
            "policy_sha256": self.sandbox.policy.sha256,
        })
        return float(reward), outcome


def make_train_scorer(rows: list[dict], policy_path: Path, concurrency: int = 1) -> LocalTrainScorer:
    """Build a scorer over verified training rows only."""
    for row in rows:
        validate_problem(row)
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("GRPO reward data must contain train rows only")
    return LocalTrainScorer(rows, policy_path, concurrency)


def _validation_ids(path: Path, rows: list[dict]) -> list[str]:
    if len(rows) != 32 or any(row.get("split") != "validation" for row in rows):
        raise ValueError("expected exactly 32 frozen validation rows")
    if normalized_file_sha256(path) != FULL_VALIDATION_SHA256:
        raise ValueError("validation data does not match the frozen v9 split")
    prompt_rows = [{field: row[field] for field in PROMPT_FIELDS} for row in rows]
    prompts = parse_prompt_export(canonical_jsonl(prompt_rows))
    return [row["problem_id"] for row in prompts]


def _read_candidates(path: Path, expected_ids: list[str]) -> list[dict]:
    raw = path.read_bytes()
    if b"\r" in raw or not raw.endswith(b"\n"):
        raise ValueError("candidate JSONL must use LF and end with a newline")
    lines = raw.decode("utf-8").splitlines()
    if len(lines) != len(expected_ids):
        raise ValueError("candidate JSONL must contain exactly 32 rows")
    fields = {"problem_id", "completion", "candidate_sha256", "generated_tokens",
              "generation_ms", "finish_reason"}
    candidates = [strict_loads(line) for line in lines]
    if any(not isinstance(row, dict) or set(row) != fields for row in candidates):
        raise ValueError("candidate JSONL fields differ from the frozen generation format")
    if [row["problem_id"] for row in candidates] != expected_ids:
        raise ValueError("candidate grid must match frozen validation IDs and order exactly")
    for row in candidates:
        completion = row["completion"]
        if not isinstance(completion, str):
            raise ValueError("candidate completion must be a string")
        if hashlib.sha256(completion.encode("utf-8")).hexdigest() != row["candidate_sha256"]:
            raise ValueError("candidate completion hash mismatch")
        if (row["finish_reason"] != "eos_or_length"
                or type(row["generated_tokens"]) is not int
                or not 0 <= row["generated_tokens"] <= 512
                or type(row["generation_ms"]) not in {int, float}
                or not math.isfinite(row["generation_ms"])
                or row["generation_ms"] < 0):
            raise ValueError("candidate generation metadata differs from the frozen protocol")
    return candidates


def score_validation_candidates(
    validation_jsonl: Path,
    candidates_path: Path,
    policy_path: Path,
    *,
    seed: int,
    step: int,
    run_id: str,
    parent_evaluation_run_id: str,
) -> dict:
    """Score caller-generated greedy candidates against the frozen validation set."""
    if seed != 17 or type(step) is not int or step < 1:
        raise ValueError("checkpoint validation requires seed 17 and a positive step")
    rows = load_problems(validation_jsonl)
    ids = _validation_ids(validation_jsonl, rows)
    candidates = _read_candidates(candidates_path, ids)

    policy = Policy.load(policy_path)
    expected_sandbox = _SFT_PROTOCOL["sandbox"]
    if (policy.sha256 != _SFT_PROTOCOL["policy_sha256"]
            or policy.wall_seconds != expected_sandbox["wall_timeout_seconds"]
            or policy.cpu_seconds != expected_sandbox["cpu_timeout_seconds"]):
        raise ValueError("validation policy differs from the frozen SFT parent protocol")
    sandbox = DockerSandbox(policy)
    sandbox.available()

    details = []
    for row, candidate in zip(rows, candidates):
        extracted = extract_module(candidate["completion"])
        if extracted.status != "VALID":
            result = {"status": "INVALID_OUTPUT", "solved": False,
                      "reason": extracted.reason, "passed_tests": 0,
                      "total_tests": len(row["tests"])}
        else:
            suite = execute_suite(sandbox, row, extracted.module.decode("utf-8"))
            if suite["status"] in {"INTERNAL_ERROR", "SANDBOX_UNAVAILABLE", "INFRASTRUCTURE_ERROR"}:
                raise RuntimeError(f"sandbox infrastructure failed for {row['problem_id']}: {suite['status']}")
            if suite["status"] not in STATUSES:
                raise RuntimeError(f"unclassified sandbox status for {row['problem_id']}: {suite['status']}")
            passed = len(suite.get("passed_ids", []))
            result = {"status": suite["status"],
                      "solved": suite["status"] == "OK" and passed == len(row["tests"]),
                      "passed_tests": passed, "total_tests": len(row["tests"])}
        details.append({"problem_id": row["problem_id"], **result,
                        "candidate_sha256": candidate["candidate_sha256"],
                        "generation_ms": candidate["generation_ms"],
                        "generated_tokens": candidate["generated_tokens"]})

    solved = sum(detail["solved"] for detail in details)
    return {
        "evidence_kind": "EXPLORATORY_GRPO_CONTINUATION_GREEDY_VALIDATION",
        "evaluation_run_id": str(uuid.uuid4()),
        "training_run_id": run_id,
        "parent_evaluation_run_id": parent_evaluation_run_id,
        "split": "validation", "seed": seed, "step": step,
        "problems": 32, "solved": solved, "pass_at_1": solved / 32,
        "dataset_sha256": FULL_VALIDATION_SHA256,
        "prompt_export_sha256": PROMPT_EXPORT_SHA256,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "ordered_problem_ids_sha256": ORDERED_PROBLEM_IDS_SHA256,
        "candidate_file_sha256": hashlib.sha256(candidates_path.read_bytes()).hexdigest(),
        "policy_sha256": policy.sha256,
        "image_digest": policy.image,
        "wall_timeout_seconds": policy.wall_seconds,
        "cpu_timeout_seconds": policy.cpu_seconds,
        "generation": _SFT_PROTOCOL["generation"],
        "results": details,
    }
