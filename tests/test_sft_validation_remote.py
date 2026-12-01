from __future__ import annotations

import hashlib
import json
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sft_validation_remote as client
import sft_evaluator_worker as worker


def candidates(ids: list[str]) -> bytes:
    rows = []
    for problem_id in ids:
        completion = "def solve():\n    return 1\n"
        rows.append({
            "problem_id": problem_id,
            "completion": completion,
            "candidate_sha256": hashlib.sha256(completion.encode()).hexdigest(),
            "generated_tokens": 8,
            "generation_ms": 1.25,
            "finish_reason": "eos_or_length",
        })
    return ("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)).encode()


def request_for(ids: list[str], raw_candidates: bytes) -> dict:
    return {
        "schema_version": 1,
        "request_id": str(uuid.uuid4()),
        "evaluation_run_id": str(uuid.uuid4()),
        "mode": "parent",
        "training_run_id": "test-run-17",
        "parent_evaluation_run_id": None,
        "seed": 17,
        "step": 0,
        "worker_id": "cpu-evaluator-test",
        "split": "validation",
        "dataset_sha256": worker.VALIDATION_SHA256,
        "prompt_export_sha256": worker.PROMPT_EXPORT_SHA256,
        "prompt_template_sha256": worker.PROMPT_TEMPLATE_SHA256,
        "ordered_problem_ids_sha256": worker.ORDERED_IDS_SHA256,
        "candidate_file_sha256": hashlib.sha256(raw_candidates).hexdigest(),
        "adapter_sha256": worker.PARENT_ADAPTER_SHA256[17],
        "model_revision": worker.MODEL_REVISION,
        "tokenizer_sha256": worker.TOKENIZER_SHA256,
        "candidate_jsonl": raw_candidates.decode(),
    }


class RemoteEvaluatorProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"problem-{i:02}" for i in range(32)]
        self.candidate_bytes = candidates(self.ids)
        self.request = request_for(self.ids, self.candidate_bytes)

    def test_request_accepts_frozen_shape_and_candidate_hashes(self):
        raw = json.dumps(self.request, separators=(",", ":")).encode()
        parsed, candidate_bytes = worker.parse_request(
            raw, worker_id="cpu-evaluator-test", expected_ids=self.ids
        )
        self.assertEqual(parsed["seed"], 17)
        self.assertEqual(candidate_bytes, self.candidate_bytes)

    def test_request_rejects_extra_fields_and_path_injection(self):
        extra = dict(self.request, command="cat /etc/passwd")
        with self.assertRaisesRegex(ValueError, "strict protocol schema"):
            worker.parse_request(json.dumps(extra).encode(), worker_id="cpu-evaluator-test",
                                 expected_ids=self.ids)

    def test_request_rejects_bad_candidate_hash(self):
        rows = [json.loads(line) for line in self.candidate_bytes.decode().splitlines()]
        rows[0]["candidate_sha256"] = "0" * 64
        bad_bytes = ("".join(json.dumps(row, separators=(",", ":")) + "\n"
                     for row in rows)).encode()
        changed = request_for(self.ids, bad_bytes)
        with self.assertRaisesRegex(ValueError, "candidate completion hash mismatch"):
            worker.parse_request(json.dumps(changed).encode(), worker_id="cpu-evaluator-test",
                                 expected_ids=self.ids)

    def test_request_rejects_duplicate_or_reordered_candidates(self):
        changed_rows = [json.loads(line) for line in self.candidate_bytes.decode().splitlines()]
        changed_rows[-1]["problem_id"] = changed_rows[0]["problem_id"]
        changed_bytes = ("".join(json.dumps(row, separators=(",", ":")) + "\n"
                         for row in changed_rows)).encode()
        changed = request_for(self.ids, changed_bytes)
        with self.assertRaisesRegex(ValueError, "missing, duplicated, or out of order"):
            worker.parse_request(json.dumps(changed).encode(), worker_id="cpu-evaluator-test",
                                 expected_ids=self.ids)

    def test_request_rejects_wrong_worker_and_oversize_input(self):
        raw = json.dumps(self.request).encode()
        with self.assertRaisesRegex(ValueError, "worker identity mismatch"):
            worker.parse_request(raw, worker_id="another-worker", expected_ids=self.ids)
        with self.assertRaisesRegex(ValueError, "size limit"):
            worker.parse_request(b" " * (worker.MAX_REQUEST_BYTES + 1),
                                 worker_id="cpu-evaluator-test", expected_ids=self.ids)

    def test_aggregate_redacts_per_problem_details(self):
        details = [
            {"problem_id": item, "status": "OK", "solved": index < 9}
            for index, item in enumerate(self.ids)
        ]
        detailed = {
            "split": "validation", "problems": 32, "solved": 9,
            "dataset_sha256": worker.VALIDATION_SHA256,
            "policy_sha256": worker.POLICY_SHA256,
            "image_digest": worker.IMAGE_DIGEST,
            "results": details,
        }
        aggregate = worker.validate_report(
            detailed, self.request, worker_id="cpu-evaluator-test"
        )
        self.assertEqual(aggregate["pass_at_1"], 9 / 32)
        self.assertNotIn("results", aggregate)
        self.assertNotIn('"problem_id":', json.dumps(aggregate))

    def test_client_rejects_detailed_or_mismatched_aggregate(self):
        details = [
            {"problem_id": item, "status": "OK", "solved": index < 9}
            for index, item in enumerate(self.ids)
        ]
        detailed = {
            "split": "validation", "problems": 32, "solved": 9,
            "dataset_sha256": worker.VALIDATION_SHA256,
            "policy_sha256": worker.POLICY_SHA256,
            "image_digest": worker.IMAGE_DIGEST,
            "results": details,
        }
        aggregate = worker.validate_report(
            detailed, self.request, worker_id="cpu-evaluator-test"
        )
        aggregate.update({
            "detail_report_sha256": "a" * 64,
            "wall_timeout_seconds": 60,
            "cpu_timeout_seconds": 30,
        })
        aggregate["failure_counts_by_status"] = {"OK": 32}
        valid = json.dumps(aggregate).encode()
        self.assertEqual(client.validate_aggregate(
            valid, request=self.request, worker_id="cpu-evaluator-test"
        )["solved"], 9)
        exposed = dict(aggregate, results=details)
        with self.assertRaisesRegex(ValueError, "aggregate-only schema"):
            client.validate_aggregate(json.dumps(exposed).encode(),
                                      request=self.request, worker_id="cpu-evaluator-test")

    def test_ordered_ids_hash_uses_newline_delimited_bytes(self):
        expected = hashlib.sha256("\n".join(self.ids).encode()).hexdigest()
        self.assertEqual(worker.ordered_ids_sha256(self.ids), expected)


if __name__ == "__main__":
    unittest.main()
