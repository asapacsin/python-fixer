import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_sft_continuation import verify_live_training_gpu
from python_fixer.training.runs import (
    ValidationPlateau,
    copy_verified_checkpoint,
    seal_checkpoint,
    verify_checkpoint,
)


class SFTContinuationStateTests(unittest.TestCase):
    def test_live_gpu_identity_must_match_preflight(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            device_count=lambda: 1,
            mem_get_info=lambda device: (0, 80 * 1024**3),
            get_device_name=lambda device: "NVIDIA H200",
        )
        torch = SimpleNamespace(cuda=cuda)
        preflight = {"name": "NVIDIA H200", "device": 0, "uuid": "GPU-live",
                     "total_memory_bytes": 80 * 1024**3}
        with patch.dict(os.environ, {}, clear=True):
            with patch("scripts.run_sft_continuation.subprocess.run",
                       side_effect=(SimpleNamespace(stdout="GPU-live\n"),
                                    SimpleNamespace(stdout="GPU-live\n"))) as run:
                self.assertEqual(verify_live_training_gpu(preflight, torch), preflight)
        self.assertEqual(run.call_args_list[0].args[0],
                         ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"])
        self.assertEqual(run.call_args_list[1].args[0][-1], "GPU-live")

    def test_stale_gpu_uuid_cannot_reuse_training_preflight(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            device_count=lambda: 1,
            mem_get_info=lambda device: (0, 80 * 1024**3),
            get_device_name=lambda device: "NVIDIA H200",
        )
        torch = SimpleNamespace(cuda=cuda)
        preflight = {"name": "NVIDIA H200", "device": 0, "uuid": "GPU-old",
                     "total_memory_bytes": 80 * 1024**3}
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-live"}):
            with patch("scripts.run_sft_continuation.subprocess.run",
                       return_value=SimpleNamespace(stdout="GPU-live\n")):
                with self.assertRaisesRegex(ValueError, "uuid differs"):
                    verify_live_training_gpu(preflight, torch)

    def test_live_gpu_uuid_uses_cuda_visible_device_mapping(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 1,
            device_count=lambda: 2,
            mem_get_info=lambda device: (0, 80 * 1024**3),
            get_device_name=lambda device: "NVIDIA H200",
        )
        torch = SimpleNamespace(cuda=cuda)
        preflight = {"name": "NVIDIA H200", "device": 1, "uuid": "GPU-second",
                     "total_memory_bytes": 80 * 1024**3}
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "GPU-first,GPU-second"}):
            with patch("scripts.run_sft_continuation.subprocess.run",
                       return_value=SimpleNamespace(stdout="GPU-second\n")) as run:
                self.assertEqual(verify_live_training_gpu(preflight, torch), preflight)
        self.assertEqual(run.call_args.args[0][-1], "GPU-second")

    def test_unmapped_multi_gpu_host_fails_closed(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            device_count=lambda: 2,
            mem_get_info=lambda device: (0, 80 * 1024**3),
            get_device_name=lambda device: "NVIDIA H200",
        )
        torch = SimpleNamespace(cuda=cuda)
        preflight = {"name": "NVIDIA H200", "device": 0, "uuid": "GPU-first",
                     "total_memory_bytes": 80 * 1024**3}
        with patch.dict(os.environ, {}, clear=True):
            with patch("scripts.run_sft_continuation.subprocess.run",
                       return_value=SimpleNamespace(stdout="GPU-first\nGPU-second\n")):
                with self.assertRaisesRegex(RuntimeError, "set CUDA_VISIBLE_DEVICES"):
                    verify_live_training_gpu(preflight, torch)

    def test_changed_visible_gpu_memory_fails_even_when_parent_uuid_matches(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            device_count=lambda: 1,
            mem_get_info=lambda device: (0, 20 * 1024**3),
            get_device_name=lambda device: "NVIDIA H200",
        )
        torch = SimpleNamespace(cuda=cuda)
        preflight = {"name": "NVIDIA H200", "device": 0, "uuid": "GPU-parent",
                     "total_memory_bytes": 80 * 1024**3}
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-parent"}):
            with patch("scripts.run_sft_continuation.subprocess.run",
                       return_value=SimpleNamespace(stdout="GPU-parent\n")):
                with self.assertRaisesRegex(ValueError, "total_memory_bytes differs"):
                    verify_live_training_gpu(preflight, torch)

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
