"""Continue one saved SFT adapter using prompt-only GPU inputs and aggregate scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    17: "a9e7892efa7f3a74a4b32eee9375beed66ced49d9af9e8f314c7ca7438710b90",
    29: "1a0f1ed012e0be7ce1dbf9f2645f1276f40dc9329afe88dcbeec8b2f39cef7db",
    43: "a2f4366743eb30e4f8e0e8034692012aab1149d20ad84966c11eb74ee6a27bfd",
}
TRAIN_SHA = "3cc3007c724d89692b24573af28f3882aba9407edabc4d07734ad8dfbcc67928"
VALIDATION_SHA = "2b8b2a47ac3686d826ab8b764415cc163efe9b584e02853f4269fadd5c6e8c60"
VALIDATION_WINDOWS_RAW_SHA = "5cc7e23ba5ae87b14a5e0eaf0e1e5ea89fb6c572b1d36e4d20b3fee543015578"
PROMPT_TEMPLATE_SHA = "1024946cb33f9cfa8675ad1ce45c4333867f6cf459dfd91d48f74f2bf00d5a66"
ORDERED_IDS_SHA = "5ee27000ad481892238942786b4f21bc7c537c45e75e3cdece4e16d0c9885022"
PROMPT_EXPORT_SHA = "37d3ec290fdb4a368a9c1a5145da9096d87ea5b701217da7005fd1f8698bd511"
POLICY_SHA = "ef57d86418574c34a58413d6986cc9d0b5e81aa08d4d0fe6a1f4ffddcec4c435"
TEST_SHA = "2f656913b1d80f0ae02a488856927201842cf3595c04b6f1313897b396b18ba9"
MODEL_SHA = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
INTERVAL = 25
PATIENCE = 1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_data_sha256(path: Path) -> str:
    raw = Path(path).read_bytes()
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError(f"unexpected bare carriage return in dataset {path}")
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def load_prompt_export(path: Path, manifest_path: Path | None = None) -> tuple[list[dict], dict]:
    from scripts.export_sft_validation_prompts import FIELDS

    manifest_path = manifest_path or path.with_suffix(path.suffix + ".manifest.json")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest = {
        "schema_version": 1, "source_validation_sha256": VALIDATION_SHA,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA,
        "ordered_problem_ids_sha256": ORDERED_IDS_SHA,
        "prompt_export_sha256": PROMPT_EXPORT_SHA, "rows": 32,
        "fields": list(FIELDS),
    }
    if digest != PROMPT_EXPORT_SHA or any(manifest.get(k) != v for k, v in expected_manifest.items()):
        raise ValueError("prompt-only validation export or provenance manifest is invalid")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if (len(rows) != 32 or any(not isinstance(row, dict) or set(row) != set(FIELDS) for row in rows)
            or any(row.get("split") != "validation" for row in rows)
            or any(not all(isinstance(row.get(field), str) for field in FIELDS) for row in rows)
            or len({row["problem_id"] for row in rows}) != 32):
        raise ValueError("GPU input must contain exactly 32 prompt-only validation rows")
    ids_sha = hashlib.sha256("\n".join(row["problem_id"] for row in rows).encode()).hexdigest()
    if ids_sha != ORDERED_IDS_SHA:
        raise ValueError("prompt export problem order differs from the frozen validation split")
    return rows, manifest


def validate_aggregate_report(report: dict, *, seed: int, step: int,
                              worker_id: str, adapter_sha256: str | None = None,
                              training_run_id: str | None = None,
                              image_digest: str | None = None) -> None:
    required = {
        "schema_version", "evidence_kind", "evaluation_run_id", "request_id", "split",
        "seed", "step", "evaluator_worker_id", "evaluator_worker_role", "problems",
        "solved", "pass_at_1", "dataset_sha256", "prompt_export_sha256",
        "prompt_template_sha256", "ordered_problem_ids_sha256", "candidate_file_sha256",
        "detail_report_sha256", "adapter_sha256", "training_run_id", "model_revision",
        "tokenizer_sha256", "policy_sha256", "image_digest", "wall_timeout_seconds",
        "cpu_timeout_seconds", "failure_counts_by_status", "improved_problems",
        "regressed_problems",
    }
    if "results" in report or not required.issubset(report):
        raise ValueError("evaluator must return an aggregate-only report with complete provenance")
    if (type(report.get("seed")) is not int or type(report.get("step")) is not int
            or report["step"] < 0):
        raise ValueError("evaluator seed and nonnegative step must be integers")
    fixed = {
        "schema_version": 1,
        "evidence_kind": "EXPLORATORY_SFT_CONTINUATION_GREEDY_VALIDATION_AGGREGATE",
        "split": "validation", "seed": seed, "step": step,
        "evaluator_worker_id": worker_id, "evaluator_worker_role": "cpu-evaluator",
        "problems": 32, "dataset_sha256": VALIDATION_SHA,
        "prompt_export_sha256": PROMPT_EXPORT_SHA,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA,
        "ordered_problem_ids_sha256": ORDERED_IDS_SHA,
        "model_revision": MODEL_REVISION, "tokenizer_sha256": MODEL_SHA["tokenizer.json"],
        "policy_sha256": POLICY_SHA, "wall_timeout_seconds": 60,
        "cpu_timeout_seconds": 30,
    }
    if image_digest is not None:
        fixed["image_digest"] = image_digest
    if any(report.get(key) != value for key, value in fixed.items()):
        raise ValueError("evaluator report provenance, policy, identity, or coverage changed")
    for key in ("evaluation_run_id", "request_id", "evaluator_worker_id", "adapter_sha256",
                "training_run_id", "model_revision", "tokenizer_sha256", "image_digest"):
        if not isinstance(report.get(key), str) or not report[key].strip():
            raise ValueError(f"evaluator report is missing {key}")
    if adapter_sha256 is not None and report["adapter_sha256"] != adapter_sha256:
        raise ValueError("evaluator report is bound to a different adapter")
    if training_run_id is not None and report["training_run_id"] != training_run_id:
        raise ValueError("evaluator report is bound to a different training run")
    for key in ("candidate_file_sha256", "detail_report_sha256"):
        value = report[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"evaluator report has invalid {key}")
    adapter = report["adapter_sha256"]
    if len(adapter) != 64 or any(c not in "0123456789abcdef" for c in adapter):
        raise ValueError("evaluator report has invalid adapter_sha256")
    solved = report.get("solved")
    if type(solved) is not int or not 0 <= solved <= 32:
        raise ValueError("evaluator solved count must be an integer between 0 and 32")
    pass_at_1 = report.get("pass_at_1")
    if (isinstance(pass_at_1, bool) or not isinstance(pass_at_1, (int, float))
            or pass_at_1 != solved / 32):
        raise ValueError("evaluator pass_at_1 does not match solved/problems")
    counts = report.get("failure_counts_by_status")
    if (not isinstance(counts, dict) or any(not isinstance(k, str) or type(v) is not int or v < 0
                                            for k, v in counts.items())
            or sum(counts.values()) != 32):
        raise ValueError("failure_counts_by_status must total 32")
    for key in ("improved_problems", "regressed_problems"):
        if type(report.get(key)) is not int or not 0 <= report[key] <= 32:
            raise ValueError(f"{key} must be an aggregate integer count")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def mirror_file(source: Path, destination: Path) -> None:
    """Atomically mirror a run record to the persistent PC sync mount."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.copy2(source, temporary)
    if sha256(source) != sha256(temporary):
        temporary.unlink(missing_ok=True)
        raise IOError(f"run-record mirror hash mismatch: {source}")
    os.replace(temporary, destination)


def directory_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): sha256(path)
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def verify_live_training_gpu(preflight_gpu: dict, torch_module) -> dict:
    """Reject a preflight report unless it names the CUDA device used now."""
    from python_fixer.training.gpu_identity import live_cuda_gpu_identity

    live = live_cuda_gpu_identity(torch_module)
    for field in ("name", "device", "uuid", "total_memory_bytes"):
        if preflight_gpu.get(field) != live[field]:
            raise ValueError(
                f"live GPU {field} differs from the recorded preflight; rerun preflight"
            )
    return live


class ValidationStopCallback:
    def __new__(cls, *, seed, run_dir, mirror_dir, validation_command, start_step,
                validation_data, parent_solved, prior_evaluations,
                parent_policy_sha256, evaluator_worker_id, wall_budget_seconds, budget_started,
                prior_budget_seconds, hourly_cost_yuan, run_manifest,
                train_example_count):
        from transformers import TrainerCallback

        class Callback(TrainerCallback):
            def __init__(self):
                self.started = time.monotonic()
                observations = prior_evaluations
                last_eval_step = observations[-1]["step"] if observations else 0
                self.next_eval = start_step if start_step > last_eval_step else start_step + INTERVAL
                best_solved = observations[-1]["best_solved"] if observations else parent_solved
                best_step = observations[-1]["best_step"] if observations else 0
                patience_count = (observations[-1]["checks_without_improvement"]
                                  if observations else 0)
                self.state = __import__(
                    "python_fixer.training.runs", fromlist=["ValidationPlateau"]
                ).ValidationPlateau(best_solved, 32, PATIENCE, best_step, patience_count)
                self.evaluations = list(observations)
                self.best_dir = run_dir / "best"
                self.latest_dir = run_dir / "latest"
                self.eval_dir = run_dir / "evaluations"
                self.mirror_dir = mirror_dir
                self.mirror_run = mirror_dir / f"seed-{seed}" / "runs" / run_dir.name
                self.run_manifest = run_manifest
                self.policy_sha256 = parent_policy_sha256
                self.evaluator_worker_id = evaluator_worker_id
                self.wall_budget_seconds = wall_budget_seconds
                self.budget_started = budget_started
                self.prior_budget_seconds = prior_budget_seconds
                self.hourly_cost_yuan = hourly_cost_yuan
                self.stop_reason = None
                self.last_adapter_grad_norm = None

            def _elapsed_budget(self):
                return self.prior_budget_seconds + (time.monotonic() - self.budget_started)

            def _record_budget(self):
                elapsed = self._elapsed_budget()
                state_path = run_dir / "budget-state.json"
                write_json(state_path, {
                    "total_budget_seconds": self.wall_budget_seconds,
                    "cumulative_elapsed_seconds": elapsed,
                    "hourly_cost_yuan": self.hourly_cost_yuan,
                    "estimated_spend_yuan": elapsed * self.hourly_cost_yuan / 3600,
                    "billing_status": "ESTIMATED_FROM_OPERATOR_RATE_NOT_PROVIDER_BILLING",
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
                mirror_file(state_path, self.mirror_run / state_path.name)

            def _run_validation_command(self, command, control, candidate):
                remaining = self.wall_budget_seconds - self._elapsed_budget() - 60
                if remaining <= 0:
                    self.stop_reason = "spend_ceiling"
                    control.should_training_stop = True
                    shutil.rmtree(candidate, ignore_errors=True)
                    return False
                process = subprocess.Popen(command)
                while True:
                    remaining = self.wall_budget_seconds - self._elapsed_budget() - 60
                    if remaining <= 0:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                        self._record_budget()
                        self.stop_reason = "spend_ceiling"
                        control.should_training_stop = True
                        shutil.rmtree(candidate, ignore_errors=True)
                        return False
                    try:
                        return_code = process.wait(timeout=min(15, remaining))
                        self._record_budget()
                        if return_code:
                            raise subprocess.CalledProcessError(return_code, command)
                        return True
                    except subprocess.TimeoutExpired:
                        self._record_budget()

            def _backup(self, trainer, destination):
                from python_fixer.training.runs import (
                    copy_verified_checkpoint, seal_checkpoint, verify_checkpoint,
                )
                checkpoint = run_dir / "trainer" / f"checkpoint-{trainer.state.global_step}"
                if checkpoint.exists() and not verify_checkpoint(checkpoint):
                    shutil.rmtree(checkpoint)
                if not checkpoint.exists():
                    # Includes optimizer, scheduler, RNG and trainer state.
                    trainer._save_checkpoint(trainer.model, trial=None)
                    seal_checkpoint(checkpoint, trainer.state.global_step)
                backup = destination / checkpoint.name
                moving_latest = destination.name == "latest"
                copy_verified_checkpoint(checkpoint, backup, replace=moving_latest)
                mirror = self.mirror_run / destination.name / checkpoint.name
                copy_verified_checkpoint(checkpoint, mirror, replace=moving_latest)
                return backup

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return control
                import torch
                record = {
                    "seed": seed, "step": state.global_step,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metrics": logs,
                }
                if self.last_adapter_grad_norm is not None:
                    record["adapter_grad_norm_before_last_optimizer_step"] = self.last_adapter_grad_norm
                if torch.cuda.is_available():
                    record["cuda_allocated_bytes"] = torch.cuda.memory_allocated()
                    record["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
                    record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                input_tokens = getattr(state, "num_input_tokens_seen", None)
                if input_tokens is not None:
                    record["cumulative_input_tokens_seen"] = int(input_tokens)
                    record["token_count_basis"] = "transformers TrainerState.num_input_tokens_seen"
                steps_per_epoch = (train_example_count + 15) // 16
                full_epochs, partial_steps = divmod(state.global_step, steps_per_epoch)
                record["cumulative_examples_seen"] = (
                    full_epochs * train_example_count + min(partial_steps * 16, train_example_count)
                )
                elapsed = self._elapsed_budget()
                record["elapsed_seconds"] = elapsed
                record["steps_per_second"] = state.global_step / elapsed if elapsed else None
                record["examples_per_second"] = record["cumulative_examples_seen"] / elapsed if elapsed else None
                with (run_dir / "training-metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                mirror_file(run_dir / "training-metrics.jsonl", self.mirror_run / "training-metrics.jsonl")
                self._record_budget()
                return control

            def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
                import torch
                gradients = [
                    parameter.grad.detach().float()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad and parameter.grad is not None
                ]
                if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
                    raise FloatingPointError("LoRA gradients are missing or nonfinite")
                squared_norm = sum(torch.sum(gradient * gradient) for gradient in gradients)
                grad_norm = torch.sqrt(squared_norm)
                if not torch.isfinite(grad_norm) or grad_norm.item() <= 0:
                    raise FloatingPointError("LoRA gradient norm is zero or nonfinite")
                self.last_adapter_grad_norm = float(grad_norm.item())
                return control

            def on_step_end(self, args, state, control, **kwargs):
                trainer_obj = self.trainer
                self._record_budget()
                if self._elapsed_budget() >= self.wall_budget_seconds - 60:
                    self._backup(trainer_obj, self.latest_dir)
                    self.stop_reason = "spend_ceiling"
                    control.should_training_stop = True
                    return control
                if state.global_step < self.next_eval:
                    return control
                if state.global_step != self.next_eval:
                    raise RuntimeError("trainer skipped a scheduled validation update")

                trainer_obj = self.trainer
                local_latest = self._backup(trainer_obj, self.latest_dir)
                candidates_path = self.eval_dir / f"step-{state.global_step}.candidates.jsonl"
                report_path = self.eval_dir / f"step-{state.global_step}.json"
                candidates_path.unlink(missing_ok=True)
                report_path.unlink(missing_ok=True)
                candidate = run_dir / "validation-candidate"
                if candidate.exists():
                    shutil.rmtree(candidate)
                trainer_obj.save_model(str(candidate))
                report_path = self.eval_dir / f"step-{state.global_step}.json"
                command = [part.format(
                    seed=seed, step=state.global_step,
                    adapter=str(candidate), output=str(report_path),
                    candidates=str(candidates_path), validation_data=str(validation_data),
                    worker_id=self.evaluator_worker_id, run_id=run_dir.name,
                    parent_evaluation_run_id=self.run_manifest["parent_validation"]["evaluation_run_id"],
                ) for part in validation_command]
                if not self._run_validation_command(command, control, candidate):
                    return control
                report = json.loads(report_path.read_text(encoding="utf-8"))
                adapter_hash = sha256(candidate / "adapter_model.safetensors")
                validate_aggregate_report(
                    report, seed=seed, step=state.global_step,
                    worker_id=self.evaluator_worker_id, adapter_sha256=adapter_hash,
                    training_run_id=run_dir.name,
                    image_digest=self.run_manifest["parent_validation"]["image_digest"],
                )
                if report["candidate_file_sha256"] != sha256(candidates_path):
                    raise ValueError("evaluator report candidate hash differs from generated candidates")
                if report["policy_sha256"] != self.policy_sha256:
                    raise ValueError("sandbox policy changed between validation evaluations")
                observation = self.state.observe(
                    split="validation", step=state.global_step, solved=report["solved"]
                )
                observation.update({
                    "seed": seed,
                    "elapsed_seconds": time.monotonic() - self.started,
                    "report_sha256": sha256(report_path),
                    "report_path": str(report_path),
                    "checkpoint": str(local_latest),
                    "evaluation_run_id": report["evaluation_run_id"],
                    "request_id": report["request_id"],
                    "adapter_sha256": report["adapter_sha256"],
                    "training_run_id": report["training_run_id"],
                    "failure_counts_by_status": report["failure_counts_by_status"],
                    "improved_problems": report["improved_problems"],
                    "regressed_problems": report["regressed_problems"],
                })
                self.evaluations.append(observation)
                if observation["improved"]:
                    self._backup(trainer_obj, self.best_dir)
                mirror_file(report_path, self.mirror_run / "evaluations" / report_path.name)
                mirror_file(candidates_path, self.mirror_run / "evaluations" / "candidates" / candidates_path.name)
                with (run_dir / "trajectory.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(observation, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                mirror_file(run_dir / "trajectory.jsonl", self.mirror_run / "trajectory.jsonl")
                self.run_manifest.update({
                    "evaluations": self.evaluations,
                    "last_completed_evaluation_step": state.global_step,
                    "best_validation_solved": self.state.best_solved,
                    "best_validation_step": self.state.best_step,
                    "checks_without_improvement": self.state.checks_without_improvement,
                })
                write_json(run_dir / "run-manifest.json", self.run_manifest)
                mirror_file(run_dir / "run-manifest.json", self.mirror_run / "run-manifest.json")
                shutil.rmtree(candidate)
                self.next_eval += INTERVAL
                if observation["should_stop"]:
                    control.should_training_stop = True
                return control

        return Callback()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=tuple(PARENTS), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--prompt-export-manifest", type=Path)
    parser.add_argument("--split-audit-report", type=Path, required=True)
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--parent-solved", type=int, required=True)
    parser.add_argument("--parent-report", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--mirror-dir", type=Path, required=True,
                        help="persistent checkpoint volume, separate from the run filesystem")
    parser.add_argument("--validation-command", nargs=argparse.REMAINDER, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--gradient-accumulation", type=int, required=True)
    parser.add_argument("--spend-ceiling-yuan", type=float, required=True)
    parser.add_argument("--hourly-cost-yuan", type=float, required=True,
                        help="current provider rate; billing is still recorded as an estimate")
    parser.add_argument("--evaluator-worker-id", required=True,
                        help="expected identity configured on the separate CPU/gVisor worker")
    args = parser.parse_args()

    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.run_dir.name)
            or args.run_dir.name in {".", ".."}):
        raise ValueError("run directory name must be a safe evaluator manifest run ID")

    if args.spend_ceiling_yuan <= 0 or args.hourly_cost_yuan <= 0:
        raise ValueError("spend ceiling and current hourly rate must be positive")
    wall_budget_seconds = args.spend_ceiling_yuan / args.hourly_cost_yuan * 3600
    if wall_budget_seconds <= 60:
        raise ValueError("spend ceiling leaves no one-minute checkpoint/shutdown reserve")
    budget_started = time.monotonic()
    if args.batch_size * args.gradient_accumulation != 16:
        raise ValueError("microbatch times accumulation must equal effective batch size 16")
    if sha256(args.adapter_dir / "adapter_model.safetensors") != PARENTS[args.seed]:
        raise ValueError("parent adapter hash differs from the frozen seed manifest")
    if canonical_data_sha256(args.train_jsonl) != TRAIN_SHA:
        raise ValueError("train data hash differs from frozen v9 train split")
    _, prompt_manifest = load_prompt_export(
        args.validation_jsonl, args.prompt_export_manifest
    )
    split_audit = json.loads(args.split_audit_report.read_text(encoding="utf-8"))
    if (split_audit.get("status") != "PASS"
            or split_audit.get("splits", {}).get("train", {}).get("sha256_lf_normalized") != TRAIN_SHA
            or split_audit.get("splits", {}).get("validation", {}).get("sha256_lf_normalized") != VALIDATION_SHA
            or split_audit.get("splits", {}).get("test", {}).get("sha256_lf_normalized") != TEST_SHA
            or split_audit.get("splits", {}).get("test", {}).get("rows") != 30
            or split_audit.get("test_rows_exported") is not False):
        raise ValueError("PASS split-disjointness report for the frozen v9 partitions is required")
    parent_report = json.loads(args.parent_report.read_text(encoding="utf-8"))
    if type(parent_report.get("step")) is not int:
        raise ValueError("parent aggregate must identify its source evaluation step")
    validate_aggregate_report(
        parent_report, seed=args.seed, step=parent_report["step"],
        worker_id=parent_report.get("evaluator_worker_id"), adapter_sha256=PARENTS[args.seed],
        training_run_id=args.run_dir.name,
    )
    if parent_report.get("solved") != args.parent_solved:
        raise ValueError("parent aggregate solved count differs from --parent-solved")
    preflight = json.loads(args.preflight_report.read_text(encoding="utf-8"))
    if preflight.get("status") != "PASS" or preflight.get("gpu", {}).get("role") != "training":
        raise ValueError("PASS training-GPU preflight is required")
    import torch
    live_gpu_identity = verify_live_training_gpu(preflight["gpu"], torch)
    if "推理" in preflight["gpu"].get("name", "") or "inference" in preflight["gpu"].get("name", "").casefold():
        raise ValueError("inference GPU cannot run this continuation")
    if (preflight.get("model", {}).get("revision") != MODEL_REVISION
            or preflight.get("model", {}).get("sha256") != MODEL_SHA
            or preflight.get("train_data_sha256") != TRAIN_SHA):
        raise ValueError("preflight does not verify the pinned model, tokenizer, and training data")
    smoke = preflight.get("sft_smoke", {})
    if (not smoke.get("steps") or not smoke.get("lora_optimizer_steps_with_nonzero_grad")
            or not smoke.get("sampled_base_tensors_unchanged") or not smoke.get("adapter_changed")
            or preflight.get("optimizer_rng_resume", {}).get("status") != "PASS"
            or preflight.get("checkpoint_readback", {}).get("status") != "PASS"):
        raise ValueError("preflight must verify training gradients, frozen base, and fresh-process resume")
    for filename, expected_hash in MODEL_SHA.items():
        if sha256(args.model_dir / filename) != expected_hash:
            raise ValueError(f"pinned model/tokenizer file hash mismatch: {filename}")

    args.run_dir.mkdir(parents=True, exist_ok=args.resume_from is not None)
    for name in ("evaluations", "trainer", "best", "latest"):
        (args.run_dir / name).mkdir(exist_ok=True)
    mirror_mount = next((path for path in (args.mirror_dir, *args.mirror_dir.parents)
                         if os.path.ismount(path)), None)
    if mirror_mount is None:
        raise ValueError("--mirror-dir must be inside a mounted persistent volume, not node-local storage")
    if os.stat(mirror_mount).st_dev == os.stat(args.run_dir).st_dev:
        raise ValueError("checkpoint mirror and training run must reside on different filesystems")
    mirror_probe = args.mirror_dir / f".sft-continuation-write-test-{os.getpid()}"
    args.mirror_dir.mkdir(parents=True, exist_ok=True)
    mirror_probe.write_text("ok", encoding="ascii")
    if mirror_probe.read_text(encoding="ascii") != "ok":
        raise OSError("checkpoint mirror read-back failed")
    mirror_probe.unlink()
    parent_copy = args.mirror_dir / f"seed-{args.seed}" / "parent-adapter"
    if parent_copy.exists():
        if (sha256(parent_copy / "adapter_model.safetensors") != PARENTS[args.seed]
                or directory_hashes(args.adapter_dir) != directory_hashes(parent_copy)):
            raise ValueError("existing mirrored parent adapter has the wrong hash")
    else:
        parent_stage = parent_copy.with_name(f".{parent_copy.name}.{os.getpid()}.tmp")
        try:
            shutil.copytree(args.adapter_dir, parent_stage)
            if directory_hashes(args.adapter_dir) != directory_hashes(parent_stage):
                raise IOError("parent adapter mirror file hashes differ")
            os.replace(parent_stage, parent_copy)
        except BaseException:
            shutil.rmtree(parent_stage, ignore_errors=True)
            raise
        if sha256(parent_copy / "adapter_model.safetensors") != PARENTS[args.seed]:
            raise IOError("parent adapter mirror failed hash verification")

    source_hashes = {
        name: sha256(ROOT / path) for name, path in {
            "runner": "scripts/run_sft_continuation.py",
            "generator": "scripts/generate_sft_continuation.py",
            "prompt_exporter": "scripts/export_sft_validation_prompts.py",
            "scorer": "scripts/score_sft_continuation.py",
            "gpu_preflight": "scripts/gpu_preflight.py",
            "gpu_identity": "src/python_fixer/training/gpu_identity.py",
            "split_audit": "scripts/audit_sft_continuation_splits.py",
            "continuation_config": "configs/sft-validation-continuation.json",
            "spec": "specs/10-sft-validation-continuation.md",
            "contract": "verification/contracts/sft-validation-continuation.json",
            "training_lock": "requirements-train.lock",
            "sft_trainer": "src/python_fixer/training/sft.py",
            "run_state": "src/python_fixer/training/runs.py",
            "data_models": "src/python_fixer/data/models.py",
            "sandbox_docker": "src/python_fixer/sandbox/docker.py",
            "sandbox_gateway": "src/python_fixer/sandbox/gateway.py",
            "sandbox_policy": "src/python_fixer/sandbox/policy.py",
            "extractor": "src/python_fixer/evaluation/extraction.py",
            "prompt_template": "configs/prompts/repair.txt",
        }.items()
    }
    protocol_identity = {
        "run_id": args.run_dir.name,
        "seed": args.seed,
        "parent_adapter_sha256": PARENTS[args.seed],
        "parent_validation_report_sha256": sha256(args.parent_report),
        "parent_evaluation_run_id": parent_report["evaluation_run_id"],
        "parent_solved": args.parent_solved,
        "parent_policy_sha256": parent_report["policy_sha256"],
        "base_model_revision": MODEL_REVISION,
        "base_model_files_sha256": MODEL_SHA,
        "train_sha256_lf_normalized": TRAIN_SHA,
        "validation_sha256_lf_normalized": VALIDATION_SHA,
        "prompt_export_sha256": PROMPT_EXPORT_SHA,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA,
        "ordered_problem_ids_sha256": ORDERED_IDS_SHA,
        "split_audit_sha256": sha256(args.split_audit_report),
        "preflight_sha256": sha256(args.preflight_report),
        "gpu_uuid": live_gpu_identity["uuid"],
        "gpu_name": live_gpu_identity["name"],
        "gpu_device": live_gpu_identity["device"],
        "gpu_total_memory_bytes": live_gpu_identity["total_memory_bytes"],
        "evaluator_worker_id": args.evaluator_worker_id,
        "validation_command_sha256": hashlib.sha256(json.dumps(
            args.validation_command, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "source_hashes": source_hashes,
        "training": {
            "effective_batch": 16, "microbatch": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "learning_rate": 2e-5, "scheduler": "constant_with_warmup",
            "warmup_steps": 5, "weight_decay": 0.01, "max_grad_norm": 1.0,
            "max_steps": 100000, "eval_interval": INTERVAL, "patience": PATIENCE,
        },
        "budget": {
            "spend_ceiling_yuan": args.spend_ceiling_yuan,
            "hourly_cost_yuan": args.hourly_cost_yuan,
        },
        "mirror": {"root": str(args.mirror_dir), "mount": str(mirror_mount)},
    }
    protocol_sha256 = hashlib.sha256(json.dumps(
        protocol_identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()

    prior_evaluations = []
    prior_manifest = {}
    prior_budget_seconds = 0.0
    if args.resume_from is not None:
        if not args.resume_from.is_relative_to(args.run_dir):
            raise ValueError("resume checkpoint must belong to this persistent run directory")
        prior_manifest = json.loads((args.run_dir / "run-manifest.json").read_text(encoding="utf-8"))
        if (prior_manifest.get("protocol_sha256") != protocol_sha256
                or prior_manifest.get("protocol_identity") != protocol_identity):
            raise ValueError("resume protocol, data, evaluator, GPU, budget, or source code changed")
        budget_state_path = args.run_dir / "budget-state.json"
        if not budget_state_path.is_file():
            raise ValueError("cannot resume without the prior cumulative spend state")
        prior_budget_seconds = float(json.loads(budget_state_path.read_text(
            encoding="utf-8")).get("cumulative_elapsed_seconds", -1))
        if not 0 <= prior_budget_seconds < wall_budget_seconds - 60:
            raise ValueError("prior run has exhausted the frozen spend ceiling")
        trajectory = args.run_dir / "trajectory.jsonl"
        if trajectory.exists():
            prior_evaluations = [json.loads(line) for line in trajectory.read_text(
                encoding="utf-8").splitlines() if line.strip()]
        previous_step = int(json.loads((args.resume_from / "trainer_state.json").read_text(
            encoding="utf-8")).get("global_step", -1))
        if previous_step < 0 or (prior_evaluations and prior_evaluations[-1]["step"] > previous_step):
            raise ValueError("resume checkpoint step conflicts with saved validation trajectory")
    import platform
    import torch
    import transformers
    import trl
    import peft
    runtime_identity = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "trl": trl.__version__,
        "peft": peft.__version__,
    }
    if args.resume_from is not None and prior_manifest.get("environment") != runtime_identity:
        raise ValueError("resume Python/package environment differs from the original run")

    started = datetime.now(timezone.utc)
    manifest = {
        "run_id": args.run_dir.name,
        "status": "RUNNING",
        "run_type": "SFT_ADAPTER_CONTINUATION_FRESH_OPTIMIZER",
        "seed": args.seed,
        "parent_adapter_sha256": PARENTS[args.seed],
        "model_revision": MODEL_REVISION,
        "model_files_sha256": MODEL_SHA,
        "tokenizer_sha256": MODEL_SHA["tokenizer.json"],
        "train_sha256": TRAIN_SHA,
        "train_raw_file_sha256": sha256(args.train_jsonl),
        "validation_sha256_lf_normalized": VALIDATION_SHA,
        "validation_prompt_export_sha256": sha256(args.validation_jsonl),
        "prompt_export_manifest_sha256": sha256(
            args.prompt_export_manifest or args.validation_jsonl.with_suffix(
                args.validation_jsonl.suffix + ".manifest.json")
        ),
        "prompt_export_manifest": prompt_manifest,
        "dataset_hash_normalization": "GPU input is prompt-only JSONL; full validation remains evaluator-side",
        "test_sha256_audit_only": TEST_SHA,
        "preflight_sha256": sha256(args.preflight_report),
        "parent_validation_report_sha256": sha256(args.parent_report),
        "parent_validation": {
            "solved": args.parent_solved,
            "problems": 32,
            "pass_at_1": args.parent_solved / 32,
            "adapter_sha256": PARENTS[args.seed],
            "policy_sha256": parent_report["policy_sha256"],
            "evaluation_run_id": parent_report["evaluation_run_id"],
            "training_run_id": parent_report["training_run_id"],
            "model_revision": parent_report["model_revision"],
            "tokenizer_sha256": parent_report["tokenizer_sha256"],
            "image_digest": parent_report["image_digest"],
        },
        "split_audit_sha256": sha256(args.split_audit_report),
        "mirror_root": str(args.mirror_dir),
        "mirror_mount": str(mirror_mount),
        "resumed_from": str(args.resume_from) if args.resume_from else None,
        "protocol_identity": protocol_identity,
        "protocol_sha256": protocol_sha256,
        "evaluations": prior_evaluations,
        "started_at": prior_manifest.get("started_at", started.isoformat()),
        "resumed_at": started.isoformat() if args.resume_from else None,
        "prior_elapsed_seconds": prior_budget_seconds,
        "config": {
            "interval": INTERVAL, "patience": PATIENCE, "learning_rate": 2e-5,
            "effective_batch": 16, "microbatch": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "spend_ceiling_yuan": args.spend_ceiling_yuan,
            "hourly_cost_yuan": args.hourly_cost_yuan,
            "billing_status": "ESTIMATED_FROM_OPERATOR_RATE_NOT_PROVIDER_BILLING",
        },
        "source": {
            **source_hashes,
        },
        "hardware": preflight["gpu"],
        "live_gpu_identity": live_gpu_identity,
    }
    write_json(args.run_dir / "run-manifest.json", manifest)
    mirror_run = args.mirror_dir / f"seed-{args.seed}" / "runs" / args.run_dir.name
    mirror_file(args.run_dir / "run-manifest.json", mirror_run / "run-manifest.json")
    for evidence_path, name in (
        (args.preflight_report, "preflight.json"),
        (args.parent_report, "parent-validation.json"),
        (args.split_audit_report, "split-audit.json"),
    ):
        mirror_file(evidence_path, mirror_run / "source-evidence" / name)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from python_fixer.data.models import load_problems
    from python_fixer.training.sft import build_examples, check_collated_labels, make_trainer
    from python_fixer.training.runs import ValidationPlateau

    if args.resume_from is not None:
        from python_fixer.training.runs import verify_checkpoint
        if not verify_checkpoint(args.resume_from):
            raise ValueError("resume checkpoint is not sealed or has a hash mismatch")

    train_rows = load_problems(args.train_jsonl)
    if len(train_rows) != 391 or any(row["split"] != "train" for row in train_rows):
        raise ValueError("expected the frozen 391-row train partition")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    examples, quarantined = build_examples(train_rows, tokenizer, 2048)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.adapter_dir, is_trainable=True, local_files_only=True)
    cfg = json.loads((ROOT / "configs/sft.json").read_text(encoding="utf-8"))
    cfg["trainer"].update({
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation,
        "learning_rate": 2e-5, "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 5, "num_train_epochs": 1000,
        "include_num_input_tokens_seen": True,
    })
    trainer = make_trainer(
        model, tokenizer, examples, cfg, str(args.run_dir / "trainer"),
        seed=args.seed, eval_strategy="no", save_steps=INTERVAL,
        save_total_limit=1000, max_steps=100000,
    )
    check_collated_labels(next(iter(trainer.get_train_dataloader())), tokenizer)
    from python_fixer.training.sft import assert_only_lora_trainable
    trainable_summary = assert_only_lora_trainable(trainer.model)
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip() or None
    git_diff = subprocess.run(
        ["git", "diff", "--binary"], cwd=ROOT, capture_output=True, check=False
    ).stdout
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, check=False
    ).stdout
    source_code_hash = hashlib.sha256(git_diff + git_status).hexdigest()
    manifest["environment"] = runtime_identity
    manifest["source"]["git_commit"] = git_commit
    manifest["source"]["working_tree_state_sha256"] = source_code_hash
    manifest["training_data"] = {
        "eligible_examples": len(examples),
        "quarantined_rows": quarantined,
        "effective_batch_size": 16,
        "steps_per_epoch": (len(examples) + 15) // 16,
        "token_counter_enabled": True,
    }
    manifest["trainable_parameters"] = trainable_summary
    write_json(args.run_dir / "run-manifest.json", manifest)
    mirror_file(args.run_dir / "run-manifest.json", mirror_run / "run-manifest.json")
    callback = ValidationStopCallback(
        seed=args.seed, run_dir=args.run_dir, mirror_dir=args.mirror_dir,
        validation_command=args.validation_command,
        validation_data=args.validation_jsonl,
        start_step=(json.loads((args.resume_from / "trainer_state.json").read_text(
            encoding="utf-8")).get("global_step", 0) if args.resume_from else 0),
        parent_solved=args.parent_solved, prior_evaluations=prior_evaluations,
        parent_policy_sha256=parent_report["policy_sha256"],
        evaluator_worker_id=args.evaluator_worker_id,
        wall_budget_seconds=wall_budget_seconds, budget_started=budget_started,
        prior_budget_seconds=prior_budget_seconds, hourly_cost_yuan=args.hourly_cost_yuan,
        run_manifest=manifest,
        train_example_count=len(examples),
    )
    callback.trainer = trainer
    trainer.add_callback(callback)
    if callback._elapsed_budget() >= wall_budget_seconds - 60:
        manifest.update({
            "status": "SPEND_CEILING",
            "stop_reason": "insufficient_budget_for_training_and_shutdown_reserve",
            "estimated_spend_yuan": round(
                (prior_budget_seconds + time.monotonic() - budget_started)
                * args.hourly_cost_yuan / 3600, 4
            ),
        })
        write_json(args.run_dir / "run-manifest.json", manifest)
        mirror_file(args.run_dir / "run-manifest.json", mirror_run / "run-manifest.json")
        return 0
    try:
        result = trainer.train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else None)
    except BaseException as exc:
        backup_error = None
        if trainer.state.global_step > 0:
            try:
                callback._backup(trainer, callback.latest_dir)
            except BaseException as backup_exc:
                backup_error = f"{type(backup_exc).__name__}: {backup_exc}"
        manifest.update({
            "status": "CHECKPOINT_BACKUP_FAILURE" if backup_error else "INTERRUPTED_OR_INFRASTRUCTURE_FAILURE",
            "stop_reason": type(exc).__name__, "error": str(exc),
            "checkpoint_backup_error": backup_error,
            "evaluations": callback.evaluations,
            "best_validation_solved": callback.state.best_solved,
            "best_validation_step": callback.state.best_step,
            "checks_without_improvement": callback.state.checks_without_improvement,
            "estimated_spend_yuan": round(
                (prior_budget_seconds + time.monotonic() - budget_started)
                * args.hourly_cost_yuan / 3600, 4
            ),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        write_json(args.run_dir / "run-manifest.json", manifest)
        mirror_file(args.run_dir / "run-manifest.json", mirror_run / "run-manifest.json")
        raise
    final_checkpoint = args.run_dir / "trainer" / f"checkpoint-{result.global_step}"
    from python_fixer.training.runs import verify_checkpoint, seal_checkpoint, copy_verified_checkpoint
    if final_checkpoint.exists():
        if not verify_checkpoint(final_checkpoint):
            seal_checkpoint(final_checkpoint, result.global_step)
    else:
        callback._backup(trainer, callback.latest_dir)
    copy_verified_checkpoint(final_checkpoint, callback.latest_dir / final_checkpoint.name, replace=True)
    copy_verified_checkpoint(final_checkpoint, mirror_run / "final" / final_checkpoint.name,
                             replace=True)
    if callback.state.best_step > 0:
        selected_checkpoint = args.run_dir / "best" / f"checkpoint-{callback.state.best_step}"
        if not verify_checkpoint(selected_checkpoint):
            raise IOError("selected validation-best checkpoint is not verified")
        selected_artifact = mirror_run / "best" / selected_checkpoint.name
    else:
        selected_checkpoint = None
        selected_artifact = args.mirror_dir / f"seed-{args.seed}" / "parent-adapter"
    manifest.update({
        "status": ("VALIDATION_PLATEAU" if callback.state.checks_without_improvement >= PATIENCE
                   else "SPEND_CEILING" if callback.stop_reason == "spend_ceiling"
                   else "INTERRUPTED_OR_STEP_LIMIT"),
        "stop_reason": ("one_valid_evaluation_without_new_best"
                        if callback.state.checks_without_improvement >= PATIENCE
                        else callback.stop_reason or "trainer_returned_before_plateau"),
        "additional_steps": result.global_step,
        "estimated_spend_yuan": round((prior_budget_seconds + time.monotonic() - budget_started)
                                       * args.hourly_cost_yuan / 3600, 4),
        "billing_status": "ESTIMATED_FROM_OPERATOR_RATE_NOT_PROVIDER_BILLING",
        "best_validation_solved": callback.state.best_solved,
        "best_validation_step": callback.state.best_step,
        "selected_checkpoint": str(selected_checkpoint) if selected_checkpoint else None,
        "selected_artifact_on_pc_mirror": str(selected_artifact),
        "selected_artifact_kind": "CONTINUATION_FULL_CHECKPOINT" if selected_checkpoint else "ORIGINAL_PARENT_ADAPTER",
        "checks_without_improvement": callback.state.checks_without_improvement,
        "evaluations": callback.evaluations,
        "quarantined_rows": quarantined,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })
    write_json(args.run_dir / "run-manifest.json", manifest)
    mirror_file(args.run_dir / "run-manifest.json", mirror_run / "run-manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
