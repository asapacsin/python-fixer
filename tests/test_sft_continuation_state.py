import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.export_sft_validation_prompts import (
    canonical_jsonl, export_prompts, parse_prompt_export,
)
from scripts import run_sft_continuation as continuation
from scripts.run_sft_continuation import (
    validate_aggregate_report, verify_live_training_gpu,
)
from scripts.score_sft_continuation import verify_cpu_evaluator
from python_fixer.training.runs import (
    ValidationPlateau,
    copy_verified_checkpoint,
    seal_checkpoint,
    verify_checkpoint,
)


class SFTContinuationStateTests(unittest.TestCase):
    def test_prompt_export_strips_evaluator_only_fields_and_binds_hashes(self):
        rows = []
        for index in range(32):
            rows.append({
                "split": "validation", "problem_id": f"p{index}",
                "behavior": "behavior", "signature": "f()", "buggy_code": "def f(): pass",
                "reference_code": "must not export", "tests": [{"expected": 1}],
            })
        full = ("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                     for row in rows)).encode()
        ids_hash = __import__("hashlib").sha256(
            "\n".join(row["problem_id"] for row in rows).encode()
        ).hexdigest()
        prompts = [{key: row[key] for key in (
            "split", "problem_id", "behavior", "signature", "buggy_code"
        )} for row in rows]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, template = root / "full.jsonl", root / "repair.txt"
            data.write_bytes(full)
            template.write_bytes(b"repair template\n")
            with patch("scripts.export_sft_validation_prompts.FULL_VALIDATION_SHA256",
                       __import__("hashlib").sha256(full).hexdigest()), \
                 patch("scripts.export_sft_validation_prompts.PROMPT_TEMPLATE_SHA256",
                       __import__("hashlib").sha256(template.read_bytes()).hexdigest()), \
                 patch("scripts.export_sft_validation_prompts.ORDERED_PROBLEM_IDS_SHA256", ids_hash), \
                 patch("scripts.export_sft_validation_prompts.PROMPT_EXPORT_SHA256",
                       __import__("hashlib").sha256(canonical_jsonl(prompts)).hexdigest()):
                exported, manifest = export_prompts(data, template)
        self.assertEqual(exported, prompts)
        self.assertEqual(set(exported[0]), {
            "split", "problem_id", "behavior", "signature", "buggy_code"
        })
        self.assertEqual(manifest["ordered_problem_ids_sha256"], ids_hash)

    def test_aggregate_validation_rejects_detailed_results(self):
        with self.assertRaisesRegex(ValueError, "aggregate-only"):
            validate_aggregate_report({"results": []}, seed=17, step=25, worker_id="worker")

    def test_gpu_prompt_parser_rejects_full_rows_even_when_content_hash_matches(self):
        rows = [{
            "split": "validation", "problem_id": f"p{index}",
            "behavior": "behavior", "signature": "f()", "buggy_code": "def f(): pass",
            "reference_code": "must not reach GPU",
        } for index in range(32)]
        raw = canonical_jsonl(rows)
        digest = __import__("hashlib").sha256(raw).hexdigest()
        with patch("scripts.export_sft_validation_prompts.PROMPT_EXPORT_SHA256", digest):
            with self.assertRaisesRegex(ValueError, "exact field allowlist"):
                parse_prompt_export(raw)

    def test_aggregate_validation_accepts_provenance_bound_summary(self):
        report = {
            "schema_version": 1,
            "evidence_kind": "EXPLORATORY_SFT_CONTINUATION_GREEDY_VALIDATION_AGGREGATE",
            "evaluation_run_id": "eval-uuid", "request_id": "request-uuid",
            "split": "validation", "seed": 17, "step": 25,
            "evaluator_worker_id": "cpu-eval", "evaluator_worker_role": "cpu-evaluator",
            "problems": 32, "solved": 5, "pass_at_1": 5 / 32,
            "dataset_sha256": continuation.VALIDATION_SHA,
            "prompt_export_sha256": continuation.PROMPT_EXPORT_SHA,
            "prompt_template_sha256": continuation.PROMPT_TEMPLATE_SHA,
            "ordered_problem_ids_sha256": continuation.ORDERED_IDS_SHA,
            "candidate_file_sha256": "a" * 64, "detail_report_sha256": "b" * 64,
            "adapter_sha256": "c" * 64, "training_run_id": "sft-run-17",
            "model_revision": continuation.MODEL_REVISION,
            "tokenizer_sha256": continuation.MODEL_SHA["tokenizer.json"],
            "policy_sha256": continuation.POLICY_SHA,
            "image_digest": "python@sha256:fixture", "wall_timeout_seconds": 60,
            "cpu_timeout_seconds": 30,
            "failure_counts_by_status": {"OK": 5, "COMPILE_ERROR": 27},
            "improved_problems": 2, "regressed_problems": 1,
        }
        validate_aggregate_report(
            report, seed=17, step=25, worker_id="cpu-eval",
            adapter_sha256="c" * 64, training_run_id="sft-run-17",
        )

    def test_cpu_evaluator_accepts_no_torch_and_no_visible_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict("os.environ", {
                "PYTHON_FIXER_WORKER_ROLE": "cpu-evaluator",
                "PYTHON_FIXER_WORKER_ID": "cpu-eval-test",
                "CUDA_VISIBLE_DEVICES": "",
            }, clear=True), patch.dict("sys.modules", {"torch": None}):
                verify_cpu_evaluator("cpu-eval-test", device_dir=Path(temporary))

    def test_cpu_evaluator_rejects_visible_cuda_device(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = {
                "PYTHON_FIXER_WORKER_ROLE": "cpu-evaluator",
                "PYTHON_FIXER_WORKER_ID": "cpu-eval-test",
                "CUDA_VISIBLE_DEVICES": "0",
            }
            with self.assertRaisesRegex(RuntimeError, "exposes a CUDA device"):
                verify_cpu_evaluator("cpu-eval-test", environ=env,
                                     device_dir=Path(temporary), torch_module=None)

    def test_cpu_evaluator_rejects_nvidia_device_node(self):
        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "nvidia0").touch()
            env = {"PYTHON_FIXER_WORKER_ROLE": "cpu-evaluator",
                   "PYTHON_FIXER_WORKER_ID": "cpu-eval-test"}
            with self.assertRaisesRegex(RuntimeError, "NVIDIA device node"):
                verify_cpu_evaluator("cpu-eval-test", environ=env,
                                     device_dir=Path(temporary), torch_module=None)

    def test_cpu_evaluator_rejects_torch_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = {"PYTHON_FIXER_WORKER_ROLE": "cpu-evaluator",
                   "PYTHON_FIXER_WORKER_ID": "cpu-eval-test"}
            torch_module = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
            with self.assertRaisesRegex(RuntimeError, "through PyTorch"):
                verify_cpu_evaluator("cpu-eval-test", environ=env,
                                     device_dir=Path(temporary), torch_module=torch_module)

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

    def test_continuation_stops_at_first_tie_or_regression(self):
        from scripts.run_sft_continuation import PATIENCE
        self.assertEqual(PATIENCE, 1)
        for solved in (18, 17):
            state = ValidationPlateau(best_solved=18, total=32, patience=PATIENCE)
            self.assertTrue(state.observe(split="validation", step=25,
                                          solved=solved)["should_stop"])
        state = ValidationPlateau(best_solved=18, total=32, patience=PATIENCE)
        self.assertFalse(state.observe(split="validation", step=25, solved=19)["should_stop"])
        self.assertTrue(state.observe(split="validation", step=50, solved=19)["should_stop"])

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
