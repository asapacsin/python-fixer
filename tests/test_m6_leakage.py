"""M6 audits on the frozen v7 data, plus M7 artifact/link checks. No torch needed."""
import importlib.util
import json
import unittest
from pathlib import Path

from python_fixer.data.models import model_view
from python_fixer.evaluation import leakage

ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "verification/evidence/m1-v7/m1-fixtures-v7"


def load(name):
    return [json.loads(l) for l in (V7 / name).read_text().splitlines() if l]


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.test = load("train.jsonl"), load("validation.jsonl"), load("test.jsonl")
        views = [model_view(r, "sft") for r in cls.train]
        cls.inputs = [json.dumps(v["prompt"]) + v["completion"] for v in views]

    def test_frozen_v7_training_views_are_clean(self):
        self.assertEqual(leakage.data_access_audit(self.train, self.val + self.test, self.inputs), [])

    def test_detects_injected_heldout_reference_and_identity(self):
        leaked = self.inputs + [self.test[0]["reference_code"]]
        self.assertTrue(leakage.data_access_audit(self.train, self.test, leaked))
        self.assertTrue(leakage.data_access_audit(self.train + [self.test[0]], self.test, self.inputs))

    def test_ngram_overlap(self):
        ref = self.test[0]["reference_code"]
        self.assertEqual(leakage.ngram_overlap(ref, [ref], n=5), 1.0)
        self.assertEqual(leakage.ngram_overlap(ref, ["unrelated text " * 10], n=5), 0.0)
        report = leakage.contamination_report(self.test, [ref], n=5)
        self.assertIn(self.test[0]["problem_id"], report["flagged"])


class FrozenDatasetTests(unittest.TestCase):
    def test_v8_and_v9_have_no_heldout_leak_or_cross_split_clone(self):
        for d in (ROOT / "verification/evidence/m1-v8/m1-fixtures-v8", ROOT / "verification/evidence/m1-v9/m1-fixtures-v9"):
            rows = lambda n: [json.loads(l) for l in (d / n).read_text().splitlines() if l]
            train, held = rows("train.jsonl"), rows("validation.jsonl") + rows("test.jsonl")
            inputs = [json.dumps(v["prompt"]) + v["completion"] for v in (model_view(r, "sft") for r in train)]
            self.assertEqual(leakage.data_access_audit(train, held, inputs), [], d.name)
            self.assertEqual(leakage.contamination_report(held, [r["reference_code"] for r in train])["flagged"], [], d.name)


class ArtifactCheckTests(unittest.TestCase):
    def test_committed_checksums_and_doc_links(self):
        spec = importlib.util.spec_from_file_location("check_artifacts", ROOT / "scripts/check_artifacts.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        self.assertEqual(mod.checksum_issues(), [])
        self.assertEqual(mod.link_issues(), [])
        # The waiver covers exactly the documented absent files, nothing else.
        strict = mod.checksum_issues(allow_known_absent=False)
        self.assertEqual(sorted(i.removeprefix("missing: ").replace("\\", "/") for i in strict),
                         sorted(mod.known_absent()))

    def test_known_absent_file_that_reappears_is_still_hash_checked(self):
        spec = importlib.util.spec_from_file_location("check_artifacts", ROOT / "scripts/check_artifacts.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "verification/e").mkdir(parents=True)
            (root / "verification/e/SHA256SUMS").write_text("0" * 64 + "  x.log\n")
            (root / "verification/known-absent-artifacts.json").write_text(
                json.dumps({"paths": ["verification/e/x.log"]}))
            self.assertEqual(mod.checksum_issues(root), [])
            (root / "verification/e/x.log").write_text("forged")
            self.assertEqual(mod.checksum_issues(root), ["hash mismatch: verification/e/x.log"])


if __name__ == "__main__":
    unittest.main()
