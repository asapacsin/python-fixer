"""Run seed-17 GRPO from the selected merged SFT checkpoint.

This entry point is intentionally config-driven. It never executes candidate code;
candidate suites run inside the configured CPU guest's gVisor sandbox.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
CHECK_INTERVAL = 30
PARENT_SOLVED = 19
DEFENSIVE_MAX_STEPS = 999_990


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(path: Path) -> tuple[dict, Path]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = {"run_id", "seed", "model_dir", "model_sha256", "train_jsonl",
                "train_jsonl_sha256", "parent_report", "run_dir", "checkpoint_mirror",
                "prompt_export"}
    missing = required - set(cfg)
    if missing:
        raise ValueError("missing config fields: " + ", ".join(sorted(missing)))
    if cfg["seed"] != 17:
        raise ValueError("this runner is for GRPO seed 17 only")
    if cfg.get("evaluation_interval_steps") != CHECK_INTERVAL or cfg.get("patience") != 1:
        raise ValueError("stopping policy must validate every 30 steps with patience 1")
    if cfg.get("minimum_improvement_solved") != 1 or cfg.get("validation_problems") != 32:
        raise ValueError("one solved problem out of 32 is the registered improvement threshold")
    if cfg.get("parent_solved") != PARENT_SOLVED:
        raise ValueError("selected seed-17 SFT parent must be the recorded 19/32 checkpoint")
    if cfg.get("trainer", {}).get("max_steps") != DEFENSIVE_MAX_STEPS:
        raise ValueError("max_steps must remain the defensive horizon; validation plateau is the normal stop")
    if cfg.get("scoring") == "cpu_guest":
        return cfg, path.resolve().parent
    if not isinstance(cfg["evaluator_command"], list) or not cfg["evaluator_command"]:
        raise ValueError("evaluator_command must be a non-empty argv list")
    if not cfg["evaluator_worker_id"] or any(not item for item in cfg["evaluator_command"]):
        raise ValueError("evaluator worker identity and every evaluator command argument must be configured")
    reward = cfg["reward"]
    for name in ("endpoint", "ca", "certificate", "key", "bindings_json"):
        if not reward.get(name):
            raise ValueError(f"reward.{name} is required; refusing to train without the isolated reward worker")
    return cfg, path.resolve().parent


def read_jsonl(path: Path) -> list[dict]:
    from python_fixer.data.models import load_problems
    rows = load_problems(path)
    if not rows or any(row.get("split") != "train" for row in rows):
        raise ValueError("GRPO reward input must contain train rows only")
    return rows


def stage_input(path: Path, content: bytes, expected_hash: str) -> None:
    """Install a missing frozen input without replacing an existing file."""
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"source hash mismatch for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass  # Caller verifies the installed bytes.
    finally:
        temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/grpo-seed17-continuation.json")
    parser.add_argument("--check", action="store_true", help="check inputs, sandbox and runtime, then exit before training")
    args = parser.parse_args()
    resources = ExitStack()
    active_manifest = None
    active_run_dir = None
    try:
        cfg, base = load_config(args.config)
        model_dir = resolve(cfg["model_dir"], base)
        train_path = resolve(cfg["train_jsonl"], base)
        parent_path = resolve(cfg["parent_report"], base)
        run_dir = resolve(cfg["run_dir"], base)
        mirror_dir = resolve(cfg["checkpoint_mirror"], base)
        prompt_export = resolve(cfg["prompt_export"], base)
        direct = cfg.get("scoring") == "cpu_guest"
        if direct:
            from scripts.export_sft_validation_prompts import PROMPT_EXPORT_SHA256
            if not prompt_export.exists():
                raw = (ROOT / "configs/grpo-validation-prompts.jsonl").read_bytes()
                stage_input(prompt_export, raw.replace(b"\r\n", b"\n"), PROMPT_EXPORT_SHA256)
            if not train_path.exists():
                raw = (ROOT / "verification/evidence/m1-v9/m1-fixtures-v9/train.jsonl").read_bytes()
                stage_input(train_path, raw.replace(b"\r\n", b"\n"), cfg["train_jsonl_sha256"])
        model_file = model_dir / "model.safetensors"
        if not model_file.is_file() or sha256(model_file) != cfg["model_sha256"]:
            raise ValueError("selected merged SFT checkpoint is missing or has a SHA-256 mismatch")
        if not train_path.is_file() or sha256(train_path) != cfg["train_jsonl_sha256"]:
            raise ValueError("frozen train-only reward dataset is missing or has a SHA-256 mismatch")
        if not prompt_export.is_file() or not parent_path.is_file():
            raise ValueError("prompt export and parent report must exist")
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        if parent.get("split") != "validation" or parent.get("solved") != PARENT_SOLVED:
            raise ValueError("parent report is not the selected seed-17 SFT 19/32 validation record")
        if parent.get("seed") != 17 or parent.get("step") != 25:
            raise ValueError("parent report must be the corrected seed-17 SFT step-25 validation record")
        if parent.get("evaluation_run_id") != "83d31d1a-8783-4fed-90bd-e16d56050db0":
            raise ValueError("parent report is not the selected corrected seed-17 SFT evaluation")
        if direct and sha256(model_dir / "tokenizer.json") != parent["tokenizer_sha256"]:
            raise ValueError("tokenizer differs from the selected SFT parent")
        if not model_dir.is_dir() or not (model_dir / "tokenizer.json").is_file():
            raise ValueError("local merged model and tokenizer are required; downloads are disabled")
        if run_dir.exists():
            raise FileExistsError(f"run directory already exists: {run_dir}")
        if (mirror_dir / cfg["run_id"]).exists():
            raise FileExistsError("checkpoint mirror already contains this run ID")
        if not run_dir.parent.is_dir():
            raise ValueError("run directory parent must already exist on provisioned run storage")
        mirror_dir.mkdir(parents=True, exist_ok=True)
        if not mirror_dir.is_dir() or not os.access(mirror_dir, os.W_OK):
            raise ValueError("persistent checkpoint mirror must already be mounted and writable")
        if os.stat(run_dir.parent).st_dev == os.stat(mirror_dir).st_dev:
            raise ValueError("checkpoint mirror must be on a different filesystem from the run directory")
        from scripts.export_sft_validation_prompts import parse_prompt_export
        prompt_rows = parse_prompt_export(prompt_export.read_bytes())
        if sha256(prompt_export) != parent.get("prompt_export_sha256"):
            raise ValueError("prompt export does not match the selected parent evaluation protocol")
        rows = read_jsonl(train_path)
        if direct:
            from scripts.grpo_guest import Guest
            guest = resources.enter_context(Guest(cfg["guest_command"]))
            guest.call("prepare", train_sha256=cfg["train_jsonl_sha256"],
                       policy_sha256=parent["policy_sha256"])

            def score(pid, source):
                return guest.call("reward", problem_id=pid, source=source)

            probe = rows[0]
            if (score(probe["problem_id"], probe["reference_code"])[0] != 1.0 or
                    score(probe["problem_id"], probe["buggy_code"])[0] != 0.0):
                raise ValueError("sandbox failed known-good and known-buggy train controls")
        else:
            from python_fixer.sandbox.client import RewardClient
            bindings_path = resolve(cfg["reward"]["bindings_json"], base)
            bindings = json.loads(bindings_path.read_text(encoding="utf-8"))
            score = RewardClient(cfg["reward"]["endpoint"], ca=str(resolve(cfg["reward"]["ca"], base)),
                                 certificate=str(resolve(cfg["reward"]["certificate"], base)),
                                 key=str(resolve(cfg["reward"]["key"], base)),
                                 bindings={row["problem_id"]: bindings[row["problem_id"]] for row in rows},
                                 run_id=cfg["run_id"]).score

        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
        from python_fixer.training.grpo import build_prompts, make_trainer
        from python_fixer.training.runs import copy_verified_checkpoint, seal_checkpoint
        from python_fixer.training.sft import assert_only_lora_trainable

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA training device is not available")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device must support BF16")
        if args.check:
            print("Input and runtime checks passed. No training steps executed.")
            return 0
        torch.cuda.set_device(0)
        from transformers import set_seed
        set_seed(cfg["seed"])
        run_dir.mkdir(parents=True)
        (run_dir / "evaluations").mkdir()
        parent_sha = sha256(model_file)
        config_sha = sha256(args.config.resolve())
        run_id = cfg["run_id"]
        if not run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for ch in run_id):
            raise ValueError("run_id must use letters, digits, dot, underscore, or hyphen")

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True,
        )
        model.to(torch.device("cuda", torch.cuda.current_device()))
        prompts, filtered = build_prompts(rows, tokenizer, cfg["trainer"]["max_prompt_length"])
        if not prompts:
            raise ValueError("all train prompts exceeded the registered prompt token limit")
        (run_dir / "filtered-prompts.json").write_text(json.dumps(filtered, indent=2) + "\n", encoding="utf-8")
        lora = LoraConfig(**cfg["lora"])
        trainer, reward = make_trainer(model, tokenizer, prompts, cfg, str(run_dir / "trainer"),
                                       score, peft_config=lora,
                                       seed=17, save_steps=CHECK_INTERVAL,
                                       save_strategy="steps", save_total_limit=None)
        trainable = assert_only_lora_trainable(trainer.model)

        manifest = {
            "schema_version": 1, "status": "RUNNING", "run_id": run_id,
            "best_step": 0, "best_validation_solved": 19, "selected_checkpoint": str(model_dir),
            "scoring": cfg.get("scoring", "remote_services"),
            "arm": "E3_GRPO_FRESH_LORA_ON_MERGED_SFT", "seed": 17,
            "parent_checkpoint": str(model_dir), "parent_model_safetensors_sha256": parent_sha,
            "parent_evaluation_run_id": parent.get("evaluation_run_id"),
            "parent_validation_solved": 19, "parent_validation_problems": 32,
            "config_sha256": config_sha, "train_jsonl_sha256": cfg["train_jsonl_sha256"],
            "prompt_export_sha256": sha256(prompt_export), "train_rows": len(rows),
            "train_prompts_kept": len(prompts), "train_prompts_filtered": len(filtered),
            "validation_prompt_rows": len(prompt_rows),
            "trainer_args": cfg["trainer"], "lora": cfg["lora"],
            "trainable": trainable, "evaluation_interval_steps": CHECK_INTERVAL,
            "minimum_improvement_solved": 1, "patience": 1, "evaluations": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        active_manifest = manifest
        active_run_dir = run_dir

        def write_manifest():
            temp = run_dir / "run-manifest.json.tmp"
            temp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(temp, run_dir / "run-manifest.json")
            backup = mirror_dir / run_id
            backup.mkdir(parents=True, exist_ok=True)
            mirrored = backup / "run-manifest.json.tmp"
            mirrored.write_bytes((run_dir / "run-manifest.json").read_bytes())
            os.replace(mirrored, backup / "run-manifest.json")

        class CheckAndMirror(TrainerCallback):
            latest_evaluation = None
            last_reward_group = 0

            def on_log(self, args, state, control, logs=None, **kwargs):
                record = {"step": state.global_step, "timestamp": datetime.now(timezone.utc).isoformat(),
                          "metrics": logs or {}}
                with (run_dir / "training-metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                groups = reward.ledger[self.last_reward_group:]
                if groups:
                    with (run_dir / "reward-ledger.jsonl").open("a", encoding="utf-8") as stream:
                        for group in groups:
                            stream.write(json.dumps({"step": state.global_step, **group}, allow_nan=False) + "\n")
                    self.last_reward_group = len(reward.ledger)
                return control

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step and state.global_step % CHECK_INTERVAL == 0:
                    control.should_save = True
                return control

            def on_save(self, args, state, control, **kwargs):
                if state.global_step % CHECK_INTERVAL == 0:
                    checkpoint = run_dir / "trainer" / f"checkpoint-{state.global_step}"
                    if not checkpoint.is_dir():
                        raise RuntimeError(f"Trainer did not write expected resumable checkpoint: {checkpoint}")
                    seal_checkpoint(checkpoint, state.global_step)
                    mirrored = mirror_dir / run_id / checkpoint.name
                    copy_verified_checkpoint(checkpoint, mirrored)
                    manifest.setdefault("checkpoints", []).append({
                        "step": state.global_step, "local": str(checkpoint), "mirror": str(mirrored),
                        "manifest_sha256": sha256(mirrored / "checkpoint-manifest.json")})
                    write_manifest()
                    adapter_dir = run_dir / "validation-adapter" / f"step-{state.global_step}"
                    adapter_dir.mkdir(parents=True, exist_ok=False)
                    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
                    output = run_dir / "evaluations" / f"step-{state.global_step}.json"
                    candidates = run_dir / "evaluations" / f"step-{state.global_step}.candidates.jsonl"
                    if direct:
                        subprocess.run([sys.executable, str(ROOT / "scripts/generate_sft_continuation.py"),
                                        "--model", str(model_dir), "--adapter", str(adapter_dir),
                                        "--data", str(prompt_export), "--output", str(candidates)],
                                       cwd=ROOT, check=True)
                        report = guest.call("validation", candidates=candidates.read_text(encoding="utf-8"),
                                            step=state.global_step, run_id=run_id,
                                            parent_evaluation_run_id=parent["evaluation_run_id"])
                        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    else:
                        command = [str(x).format(model=str(model_dir), adapter=str(adapter_dir),
                                                 prompt_export=str(prompt_export), output=str(output),
                                                 candidates=str(candidates), step=state.global_step,
                                                 run_id=run_id,
                                                 parent_evaluation_run_id=parent.get("evaluation_run_id", ""))
                                   for x in cfg["evaluator_command"]]
                        subprocess.run(command, cwd=ROOT, check=True)
                        report = json.loads(output.read_text(encoding="utf-8"))
                    if (report.get("split") != "validation" or report.get("seed") != 17
                            or report.get("step") != state.global_step
                            or report.get("solved") not in range(33)
                            or report.get("problems") != 32):
                        raise ValueError("evaluator report identity or 32-problem validation coverage is invalid")
                    (mirror_dir / run_id / output.name).write_bytes(output.read_bytes())
                    best = max([19] + [e["solved"] for e in manifest["evaluations"]])
                    improved = report["solved"] >= best + 1
                    record = {"step": state.global_step, "solved": report["solved"],
                              "problems": 32, "pass_at_1": report["solved"] / 32,
                              "improved_over_best": improved,
                              "best_before_check": best,
                              "evaluator_run_id": report.get("evaluation_run_id"),
                              "evaluator_report": str(output),
                              "parent_model_safetensors_sha256": parent_sha,
                              "config_sha256": config_sha,
                              "timestamp": datetime.now(timezone.utc).isoformat()}
                    manifest["evaluations"].append(record)
                    self.latest_evaluation = record
                    manifest["best_validation_solved"] = max(best, report["solved"])
                    manifest["latest_step"] = state.global_step
                    if improved:
                        manifest["best_step"] = state.global_step
                        manifest["selected_checkpoint"] = str(mirror_dir / run_id / f"checkpoint-{state.global_step}")
                        manifest["checks_without_improvement"] = 0
                    else:
                        manifest["checks_without_improvement"] = 1
                        manifest["status"] = "VALIDATION_PLATEAU"
                        manifest["stop_reason"] = "one 30-step check without at least one additional solved validation problem"
                        control.should_training_stop = True
                    write_manifest()
                return control

        trainer.add_callback(CheckAndMirror())
        write_manifest()
        trainer.train()
        if manifest["status"] == "RUNNING":
            manifest["status"] = "SAFETY_HORIZON_REACHED"
            manifest["stop_reason"] = (
                "defensive 999990-update Trainer horizon reached before a validation plateau; "
                "this is a safety stop, not the registered normal stopping condition"
            )
        write_manifest()
        return 0
    except Exception as exc:
        if active_manifest is not None and active_run_dir is not None:
            active_manifest["status"] = "FAILED"
            active_manifest["stop_reason"] = f"{type(exc).__name__}: {exc}"
            write_manifest()
        print(f"GRPO refused or failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        resources.close()


if __name__ == "__main__":
    raise SystemExit(main())
