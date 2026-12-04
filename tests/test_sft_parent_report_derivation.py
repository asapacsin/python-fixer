from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import derive_sft_parent_reports as derive


class SFTParentReportDerivationTests(unittest.TestCase):
    def test_derives_all_seed_reports_and_binds_hashes_without_rescoring(self):
        expected = {17: (18, "a9e7892efa7f3a74a4b32eee9375beed66ced49d9af9e8f314c7ca7438710b90"),
                    29: (17, "1a0f1ed012e0be7ce1dbf9f2645f1276f40dc9329afe88dcbeec8b2f39cef7db"),
                    43: (17, "a2f4366743eb30e4f8e0e8034692012aab1149d20ad84966c11eb74ee6a27bfd")}
        with tempfile.TemporaryDirectory() as temp:
            paths = derive.derive_reports(Path(temp) / "parent-scores")
            self.assertEqual(len(paths), 3)
            for path in paths:
                report = json.loads(path.read_text(encoding="utf-8"))
                seed = int(path.name.split("seed", 1)[1].split("-", 1)[0])
                solved, adapter_sha = expected[seed]
                rows = report["results"]
                self.assertEqual(report["evidence_kind"],
                                 "DERIVED_PARENT_SCORE_FROM_EXTENDED_PER_PROBLEM_EVALUATION")
                self.assertFalse(report["derivation_performed_scoring"])
                self.assertEqual(report["problems"], 32)
                self.assertEqual(report["sft_solved"], solved)
                self.assertEqual(sum(bool(row["solved"]) for row in rows), solved)
                self.assertEqual(len({row["problem_id"] for row in rows}), 32)
                self.assertEqual(report["metadata"]["sft_adapter_sha256"], adapter_sha)
                self.assertEqual(report["metadata"]["scoring"]["wall_timeout_seconds"], 60)
                self.assertEqual(report["metadata"]["scoring"]["cpu_timeout_seconds"], 30)
                self.assertEqual(len(report["metadata"]["source_sha256"][f"seed_{seed}_run_manifest"]), 64)
                self.assertTrue(all(len(row["candidate_sha256"]) == 64 for row in rows))

    def test_rejects_an_aggregate_from_an_unverified_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            invalid = Path(temp) / "wrong-policy.json"
            source = json.loads(derive.EXTENDED.read_text(encoding="utf-8"))
            source["policy_sha256"] = "wrong"
            invalid.write_text(json.dumps(source), encoding="utf-8")
            with patch.object(derive, "EXTENDED", invalid):
                with self.assertRaisesRegex(ValueError, "extended report does not use"):
                    derive.derive_reports(Path(temp) / "should-not-exist")

    def test_accepts_the_same_frozen_validation_with_crlf(self):
        with tempfile.TemporaryDirectory() as temp:
            validation = Path(temp) / 'validation.jsonl'
            validation.write_bytes(derive.VALIDATION.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
            with patch.object(derive, 'VALIDATION', validation):
                self.assertEqual(len(derive.derive_reports(Path(temp) / 'parent-scores')), 3)


if __name__ == "__main__":
    unittest.main()
