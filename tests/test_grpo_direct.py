from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from python_fixer.data.models import load_problems
from python_fixer.sandbox.policy import SandboxUnavailable
from scripts import grpo_local_scoring as scoring


class DirectGRPOScoringTests(unittest.TestCase):
    def test_train_scorer_uses_gateway_reward_without_duplicate_ledger(self):
        rows = load_problems(ROOT / "verification/evidence/m1-v9/m1-fixtures-v9/train.jsonl")[:1]
        policy = type("Policy", (), {
            "image": "python@sha256:" + "a" * 64,
            "sha256": "b" * 64,
        })()

        class FakeSandbox:
            def __init__(self, received_policy):
                self.policy = received_policy

            def available(self):
                return None

        class FakeGateway:
            def __init__(self, sandbox, received_rows, *, suite_role, concurrency):
                self.sandbox = sandbox
                self.rows = {row["problem_id"]: row for row in received_rows}
                self.suite_role = suite_role
                self.concurrency = concurrency

            def handle(self, request):
                row = self.rows[request["problem_id"]]
                return {
                    "request_id": request["request_id"],
                    "candidate_sha256": request["candidate_sha256"],
                    "suite_sha256": row["test_suite_sha256"],
                    "image_digest": self.sandbox.policy.image,
                    "policy_sha256": self.sandbox.policy.sha256,
                    "status": "OK", "compiled": True,
                    "fixed_failed": 2, "total_failed": 2,
                    "preserved_passed": 2, "total_passed": 2,
                    "all_passed": True,
                }

        with patch.object(scoring.Policy, "load", return_value=policy), \
                patch.object(scoring, "DockerSandbox", FakeSandbox), \
                patch.object(scoring, "Gateway", FakeGateway):
            scorer = scoring.make_train_scorer(rows, Path("unused-policy.json"))
            reward, outcome = scorer(rows[0]["problem_id"], "def repair(x): return x\n")

        self.assertEqual(reward, 1.0)
        self.assertEqual(outcome["status"], "OK")
        self.assertEqual(scorer.gateway.suite_role, "train_reward")
        self.assertFalse(hasattr(scorer, "ledger"))

    def test_validation_stops_when_isolated_docker_is_unavailable(self):
        validation = ROOT / "verification/evidence/m1-v9/m1-fixtures-v9/validation.jsonl"
        rows = load_problems(validation)
        with tempfile.TemporaryDirectory() as temporary:
            candidates_path = Path(temporary) / "candidates.jsonl"
            records = []
            for row in rows:
                completion = "def repair(x): return x\n"
                records.append({
                    "problem_id": row["problem_id"],
                    "completion": completion,
                    "candidate_sha256": hashlib.sha256(completion.encode()).hexdigest(),
                    "generated_tokens": 8,
                    "generation_ms": 1.25,
                    "finish_reason": "eos_or_length",
                })
            candidates_path.write_bytes("".join(
                json.dumps(item, separators=(",", ":")) + "\n" for item in records
            ).encode("utf-8"))

            class FakeSandbox:
                def __init__(self, policy):
                    self.policy = policy

                def available(self):
                    raise SandboxUnavailable("fake CPU guest is unavailable")

            policy_path = ROOT / "configs/sandbox-validation-extended.json"
            with patch.object(scoring, "DockerSandbox", FakeSandbox), \
                    patch.object(scoring, "execute_suite") as execute_suite:
                with self.assertRaisesRegex(SandboxUnavailable, "fake CPU guest"):
                    scoring.score_validation_candidates(
                        validation, candidates_path, policy_path,
                        seed=17, step=30, run_id="grpo-test",
                        parent_evaluation_run_id="83d31d1a-8783-4fed-90bd-e16d56050db0",
                    )
            execute_suite.assert_not_called()


if __name__ == "__main__":
    unittest.main()
