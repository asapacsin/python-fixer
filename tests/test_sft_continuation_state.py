import json
import tempfile
import unittest
from pathlib import Path

from python_fixer.training.runs import (
    ValidationPlateau,
    copy_verified_checkpoint,
    seal_checkpoint,
    verify_checkpoint,
)


class SFTContinuationStateTests(unittest.TestCase):
    def test_plateau_resets_only_on_new_validation_best(self):
        state = ValidationPlateau(best_solved=18, total=32, patience=3)
        first = state.observe(split="validation", step=25, solved=18)
        self.assertEqual(first["checks_without_improvement"], 1)
        second = state.observe(split="validation", step=50, solved=19)
        self.assertTrue(second["improved"])
        self.assertEqual(second["checks_without_improvement"], 0)
        state.observe(split="validation", step=75, solved=19)
        state.observe(split="validation", step=100, solved=18)
        final = state.observe(split="validation", step=125, solved=19)
        self.assertTrue(final["should_stop"])
        self.assertEqual(final["best_step"], 50)

    def test_plateau_rejects_non_validation_and_bad_steps(self):
        state = ValidationPlateau(best_solved=10, total=32)
        with self.assertRaises(ValueError):
            state.observe(split="test", step=25, solved=11)
        with self.assertRaises(ValueError):
            state.observe(split="validation", step=0, solved=11)

    def test_checkpoint_copy_verifies_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "optimizer.pt").write_bytes(b"optimizer-state")
            seal_checkpoint(source, 25)
            destination = root / "local" / "checkpoint-25"
            manifest = copy_verified_checkpoint(source, destination)
            self.assertEqual(manifest["step"], 25)
            self.assertTrue(verify_checkpoint(destination))
            self.assertEqual(copy_verified_checkpoint(source, destination)["step"], 25)
            (destination / "optimizer.pt").write_bytes(b"corrupt")
            self.assertFalse(verify_checkpoint(destination))
            with self.assertRaises(FileExistsError):
                copy_verified_checkpoint(source, destination)
            replacement = root / "replacement"
            replacement.mkdir()
            (replacement / "optimizer.pt").write_bytes(b"new-state")
            seal_checkpoint(replacement, 50)
            copy_verified_checkpoint(replacement, destination, replace=True)
            self.assertTrue(verify_checkpoint(destination))
            self.assertEqual((destination / "optimizer.pt").read_bytes(), b"new-state")


if __name__ == "__main__":
    unittest.main()
