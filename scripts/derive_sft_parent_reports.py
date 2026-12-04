"""Bind existing extended-policy SFT results to the frozen parent adapters.

This script does not score candidates. It converts the committed three-seed
summary plus its per-problem 60s/30s report into the per-seed report shape the
continuation runner consumes, while verifying data, policy, run-manifest and
adapter hashes first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SUMMARY = ROOT / "reports/evaluations/python-fixer-E1-three-seed-validation-20261126.json"
EXTENDED = ROOT / "reports/evaluations/python-fixer-E1-three-seed-validation-extended-20261126.json"
CONFIG = ROOT / "configs/sft-validation-continuation.json"
CONTRACT = ROOT / "verification/contracts/sft-validation-continuation.json"
POLICY_CONFIG = ROOT / "configs/sandbox-validation-extended.json"
VALIDATION = ROOT / "verification/evidence/m1-v9/m1-fixtures-v9/validation.jsonl"
BASE_MANIFEST = ROOT / "reports/evaluations/sft-continuation/qwen3-0.6b-c1899de-SHA256SUMS"
OUTPUT = ROOT / "reports/evaluations/sft-continuation/parent-scores"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSON objects in {path}")
    return rows


def parse_sha256_manifest(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})\s+(.+)", line.strip())
        if not match:
            raise ValueError(f"invalid SHA-256 manifest line in {path}")
        parsed[match.group(2)] = match.group(1)
    return parsed


def derive_reports(output_dir: Path = OUTPUT) -> list[Path]:
    summary = load_json(SUMMARY)
    extended = load_json(EXTENDED)
    config = load_json(CONFIG)
    contract = load_json(CONTRACT)
    policy_config = load_json(POLICY_CONFIG)
    validation_rows = load_jsonl(VALIDATION)
    base_hashes = parse_sha256_manifest(BASE_MANIFEST)

    from python_fixer.sandbox.policy import Policy

    frozen_policy_sha = Policy.load(POLICY_CONFIG).sha256
    raw_validation_sha = sha256_file(VALIDATION)
    normalized_validation_sha = sha256_bytes(VALIDATION.read_bytes().replace(b"\r\n", b"\n"))
    windows_validation_sha = sha256_bytes(VALIDATION.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    expected_ids = [row.get("problem_id") for row in validation_rows]

    if (extended.get("evidence_kind") != "EXPLORATORY_PAIRED_GREEDY_VALIDATION"
            or extended.get("split") != "validation"
            or extended.get("problems") != 32
            or len(validation_rows) != 32
            or len(set(expected_ids)) != 32):
        raise ValueError("the source report and frozen validation split must contain 32 unique problems")
    if (extended.get("dataset_sha256") not in {raw_validation_sha, normalized_validation_sha, windows_validation_sha}
            or extended.get("dataset_sha256") not in {
                config["validation_sha256_windows_raw"],
                config["validation_sha256_lf_normalized"],
            }):
        raise ValueError("extended report does not use the frozen validation bytes")
    if (extended.get("wall_timeout_seconds") != 60
            or extended.get("cpu_timeout_seconds") != 30
            or extended.get("policy_sha256") != frozen_policy_sha
            or extended.get("image_digest") != policy_config.get("image_digest")):
        raise ValueError("extended report does not use the frozen 60s/30s validation policy")
    if (summary.get("model_revision") != config["model_revision"]
            or summary.get("test_split_touched") is not False
            or summary.get("extended_policy_evaluation", {}).get("policy_sha256") != frozen_policy_sha
            or summary.get("extended_policy_evaluation", {}).get("score_report")
            != "reports/evaluations/python-fixer-E1-three-seed-validation-extended-20261126.json"):
        raise ValueError("three-seed summary does not bind the frozen model, split and policy")
    if (base_hashes.get("model.safetensors") is None
            or base_hashes.get("tokenizer.json") is None):
        raise ValueError("pinned base manifest must include model and tokenizer hashes")

    source_rows = extended.get("results", [])
    if ([row.get("problem_id") for row in source_rows] != expected_ids
            or len(source_rows) != 32):
        raise ValueError("extended report rows do not match validation IDs in order")

    summary_seeds = {str(item["seed"]): item for item in summary.get("seeds", [])}
    extended_seeds = extended.get("seeds", {})
    extended_summary = summary.get("extended_policy_evaluation", {}).get("seed_results", {})
    parents = {str(item["seed"]): item["adapter_sha256"] for item in contract.get("parents", [])}
    if set(summary_seeds) != {str(seed) for seed in config["seeds"]}:
        raise ValueError("three-seed summary does not contain exactly the configured seeds")
    if parents.keys() != summary_seeds.keys():
        raise ValueError("continuation contract and summary have different seed sets")

    source_hashes = {
        "three_seed_summary": sha256_file(SUMMARY),
        "extended_per_problem_report": sha256_file(EXTENDED),
        "continuation_config": sha256_file(CONFIG),
        "continuation_contract": sha256_file(CONTRACT),
        "validation_jsonl": raw_validation_sha,
        "validation_policy_config": sha256_file(POLICY_CONFIG),
        "validation_policy_sha256": frozen_policy_sha,
        "pinned_base_manifest": sha256_file(BASE_MANIFEST),
        "derivation_script": sha256_file(Path(__file__)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for parent in config["seeds"]:
        seed = int(parent)
        seed_key = str(seed)
        seed_summary = summary_seeds[seed_key]
        expected_adapter_sha = parents[seed_key]
        adapter_path = ROOT / f"models/qwen3-0.6b-sft-e1-seed{seed}/adapter_model.safetensors"
        if sha256_file(adapter_path) != expected_adapter_sha:
            raise ValueError(f"seed {seed} local parent adapter hash differs from the contract")
        if seed_summary.get("adapter_sha256") != expected_adapter_sha:
            raise ValueError(f"seed {seed} summary does not bind the contracted parent adapter")

        run_id = seed_summary.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"seed {seed} summary has no training run ID")
        run_manifest_path = ROOT / "reports/runs" / run_id / "run-manifest.json"
        run_manifest = load_json(run_manifest_path)
        manifest_adapter_sha = run_manifest.get("artifacts", {}).get(
            "adapter/adapter_model.safetensors"
        )
        if manifest_adapter_sha != expected_adapter_sha:
            raise ValueError(f"seed {seed} training manifest does not bind the parent adapter")
        source_hashes[f"seed_{seed}_run_manifest"] = sha256_file(run_manifest_path)
        source_hashes[f"seed_{seed}_adapter"] = sha256_file(adapter_path)

        per_problem = []
        for row in source_rows:
            outcome = row.get("seeds", {}).get(seed_key)
            if not isinstance(outcome, dict):
                raise ValueError(f"seed {seed} lacks a per-problem result")
            candidate_sha = outcome.get("candidate_sha256")
            if (not re.fullmatch(r"[0-9a-f]{64}", str(candidate_sha))
                    or not isinstance(outcome.get("solved"), bool)
                    or outcome.get("status") == "INFRA_ERROR"):
                raise ValueError(f"seed {seed} has an incomplete or invalid per-problem result")
            per_problem.append({
                "problem_id": row["problem_id"],
                "status": outcome["status"],
                "solved": outcome["solved"],
                "passed_tests": outcome.get("passed_tests"),
                "total_tests": outcome.get("total_tests"),
                "candidate_sha256": candidate_sha,
                "generated_tokens": outcome.get("generated_tokens"),
                "generation_ms": outcome.get("generation_ms"),
                "baseline": row.get("baseline"),
            })

        solved = sum(result["solved"] for result in per_problem)
        expected_score = extended_seeds.get(seed_key, {})
        summary_score = extended_summary.get(seed_key, {})
        if (solved != expected_score.get("solved")
                or solved != summary_score.get("solved")
                or expected_score.get("problems") != 32
                or summary_score.get("problems") != 32):
            raise ValueError(f"seed {seed} per-problem outcomes do not match aggregate score")

        report = {
            "evidence_kind": "DERIVED_PARENT_SCORE_FROM_EXTENDED_PER_PROBLEM_EVALUATION",
            "derivation_performed_scoring": False,
            "split": "validation",
            "problems": 32,
            "sft_solved": solved,
            "dataset_sha256": extended["dataset_sha256"],
            "policy_sha256": frozen_policy_sha,
            "image_digest": extended["image_digest"],
            "wall_timeout_seconds": 60,
            "cpu_timeout_seconds": 30,
            "metadata": {
                "evaluation_id": f"E1-extended-validation-seed{seed}-20261126",
                "training_run_id": run_id,
                "claim_scope": "Exploratory validation; not sealed-test evidence",
                "base_model": {
                    "repository": config["base_model"],
                    "revision": config["model_revision"],
                    "weights_sha256": base_hashes["model.safetensors"],
                },
                "tokenizer_sha256": base_hashes["tokenizer.json"],
                "sft_adapter_sha256": expected_adapter_sha,
                "generation": {
                    "decode": "greedy",
                    "enable_thinking": False,
                    "max_new_tokens": 512,
                    "batch_size": 1,
                },
                "scoring": {
                    "environment": "separate QEMU CPU worker; gVisor runsc",
                    "image_digest": extended["image_digest"],
                    "policy_sha256": frozen_policy_sha,
                    "wall_timeout_seconds": 60,
                    "cpu_timeout_seconds": 30,
                    "test_split_used": False,
                },
                "source_sha256": source_hashes,
            },
            "results": per_problem,
        }
        output_path = output_dir / f"seed{seed}-parent-extended-20261126.json"
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        outputs.append(output_path)

    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        outputs = derive_reports(args.output_dir)
    except Exception as exc:
        print(json.dumps({"status": "NOT_VERIFIED", "reason": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "PASS",
        "new_scoring_performed": False,
        "reports": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for path in outputs
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
