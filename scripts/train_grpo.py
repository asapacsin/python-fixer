"""GRPO from a merged SFT checkpoint with a fresh LoRA, validation-plateau stop and resume.

    python scripts/train_grpo.py                      # registered seed-17 run
    python scripts/train_grpo.py --check              # inputs, sandbox controls, device; no training
    python scripts/train_grpo.py --resume             # continue from the latest sealed checkpoint

Optimization is TRL 0.23.1 GRPOTrainer (Dr. GRPO loss, AdamW, constant LR after warmup).
Train rewards: every candidate is executed in gVisor (runsc) through the Docker CLI, using
the configured Docker context (an SSH endpoint on the separate CPU guest). There is no
reward server, port forward or extra process. Validation: every `evaluation_interval_steps`
updates the Trainer checkpoints. The callback then greedily decodes the 32 frozen validation
prompts with the live policy, scores them in the same sandbox and applies the plateau rule
(spec 04): stop at the first check that is not at least +1 solved over the best so far.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
RUN_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    required = {"run_id", "seed", "model_dir", "model_sha256", "train_jsonl", "train_jsonl_sha256",
                "validation_jsonl", "prompt_export", "parent", "run_dir", "checkpoint_mirror",
                "sandbox", "stopping", "device", "lora", "trainer"}
    missing = required - set(cfg)
    if missing:
        raise ValueError("missing config fields: " + ", ".join(sorted(missing)))
    if not cfg["run_id"] or not set(cfg["run_id"]) <= RUN_ID_CHARS:
        raise ValueError("run_id must use letters, digits, dot, underscore or hyphen")
    stop = cfg["stopping"]
    if stop.get("validation_problems") != 32 or stop.get("evaluation_interval_steps", 0) < 1 \
            or stop.get("patience", 0) < 1:
        raise ValueError("stopping needs 32 validation problems, a positive interval and patience")
    t = cfg["trainer"]
    if t.get("save_steps") != stop["evaluation_interval_steps"]:
        raise ValueError("trainer.save_steps must equal the validation interval")
    if t.get("save_total_limit") is not None:
        raise ValueError("save_total_limit must be null: the selected checkpoint may be any earlier one")
    if cfg["device"] not in {"cuda", "cpu"} or (cfg["device"] == "cpu") == bool(t.get("bf16")):
        raise ValueError("device must be cuda with bf16 or cpu without bf16")
    if not isinstance(cfg["sandbox"].get("docker_context"), str):
        raise ValueError("sandbox.docker_context is required")
    return cfg


def docker_endpoint(context: str) -> str:
    out = subprocess.run(["docker", "context", "inspect", context, "--format", "{{.Endpoints.docker.Host}}"],
                         capture_output=True, text=True, timeout=20)
    if out.returncode:
        raise ValueError(f"Docker context {context!r} is not configured: {out.stderr.strip()}")
    return out.stdout.strip()


def check_inputs(cfg: dict) -> dict:
    """Verify every frozen input; return resolved paths and parent identity."""
    from scripts.export_sft_validation_prompts import FULL_VALIDATION_SHA256, normalized_file_sha256, \
        parse_prompt_export
    from python_fixer.data.models import load_problems
    p = {k: resolve(cfg[k]) for k in ("model_dir", "train_jsonl", "validation_jsonl", "prompt_export",
                                       "run_dir", "checkpoint_mirror")}
    model_file = p["model_dir"] / "model.safetensors"
    if not model_file.is_file() or sha256(model_file) != cfg["model_sha256"]:
        raise ValueError(f"model weights missing or SHA-256 mismatch: {model_file}")
    if not (p["model_dir"] / "tokenizer.json").is_file():
        raise ValueError("tokenizer.json missing next to the model; downloads are disabled")
    if not p["train_jsonl"].is_file() or sha256(p["train_jsonl"]) != cfg["train_jsonl_sha256"]:
        raise ValueError("train reward registry missing or SHA-256 mismatch")
    rows = load_problems(p["train_jsonl"])
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("reward registry must contain train rows only")
    if normalized_file_sha256(p["validation_jsonl"]) != FULL_VALIDATION_SHA256:
        raise ValueError("validation file differs from the frozen v9 validation split")
    prompt_rows = parse_prompt_export(p["prompt_export"].read_bytes())
    parent = dict(cfg["parent"])
    if parent.get("report"):
        report = json.loads(resolve(parent["report"]).read_text(encoding="utf-8"))
        for key in ("solved", "seed", "step", "evaluation_run_id"):
            if report.get(key) != parent.get(key):
                raise ValueError(f"parent report {key} differs from the config")
        if report.get("split") != "validation" or report.get("prompt_export_sha256") != sha256(p["prompt_export"]):
            raise ValueError("parent report is not a validation record on the same prompt export")
        if report.get("tokenizer_sha256") and report["tokenizer_sha256"] != sha256(p["model_dir"] / "tokenizer.json"):
            raise ValueError("tokenizer differs from the evaluated parent")
    if not 0 <= parent.get("solved", -1) <= 32:
        raise ValueError("parent.solved must be the parent's validation score out of 32")
    if p["checkpoint_mirror"] is not None:
        p["checkpoint_mirror"].mkdir(parents=True, exist_ok=True)
        p["run_dir"].parent.mkdir(parents=True, exist_ok=True)
        if os.stat(p["run_dir"].parent).st_dev == os.stat(p["checkpoint_mirror"]).st_dev:
            raise ValueError("checkpoint mirror must be on a different filesystem from the run directory")
    return {"paths": p, "rows": rows, "prompt_rows": prompt_rows, "parent": parent,
            "model_sha256": sha256(model_file)}


def check_sandbox(cfg: dict, rows: list[dict]):
    """Point the Docker CLI at the CPU guest, then require reward 1.0/0.0 on known controls."""
    sb = cfg["sandbox"]
    endpoint = docker_endpoint(sb["docker_context"])
    if not endpoint.startswith("ssh://") and not sb.get("allow_local"):
        raise ValueError(f"Docker context {sb['docker_context']!r} points at {endpoint}; candidates must run "
                         "on the separate CPU guest (ssh:// endpoint). allow_local is for CPU smoke runs only")
    os.environ["DOCKER_CONTEXT"] = sb["docker_context"]
    os.environ.pop("DOCKER_HOST", None)  # DOCKER_HOST would silently override the context
    from scripts.grpo_local_scoring import make_train_scorer
    try:
        scorer = make_train_scorer(rows, resolve(sb["train_policy"]), concurrency=sb.get("reward_workers", 1))
    except ValueError as exc:
        raise ValueError(f"{exc}. The train registry must be verified under the current sandbox policy "
                         "(scripts/reverify_train_subset.py)") from exc
    probe = rows[0]
    good, bad = scorer(probe["problem_id"], probe["reference_code"])[0], scorer(probe["problem_id"], probe["buggy_code"])[0]
    if good != 1.0 or bad != 0.0:
        raise ValueError(f"sandbox controls failed: reference={good} buggy={bad}")
    return scorer, endpoint


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/grpo-seed17-continuation.json")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    manifest = None
    try:
        cfg = load_config(args.config)
        inputs = check_inputs(cfg)
        p, rows, parent = inputs["paths"], inputs["rows"], inputs["parent"]
        run_dir, mirror_root = p["run_dir"], p["checkpoint_mirror"]
        mirror = mirror_root / cfg["run_id"] if mirror_root else None
        if args.resume:
            if not (run_dir / "run-manifest.json").is_file():
                raise FileNotFoundError("--resume needs an existing run manifest")
        elif run_dir.exists() or (mirror and mirror.exists()):
            raise FileExistsError(f"run already exists ({run_dir}); use --resume or a new run_id")

        import torch
        if cfg["device"] == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise RuntimeError("a BF16-capable CUDA device is required")
        scorer, endpoint = check_sandbox(cfg, rows)
        if args.check:
            print(f"Checks passed: inputs, sandbox controls via {endpoint}, {cfg['device']} device. No training.")
            return 0

        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        from python_fixer.training.grpo import build_prompts, make_trainer
        from python_fixer.training.grpo_run import (HealthMonitor, RunManifest, ValidationStopCallback,
                                                    finish, greedy_candidates, now)
        from python_fixer.training.runs import ValidationPlateau, latest_verified_checkpoint
        from python_fixer.training.sft import assert_only_lora_trainable
        from scripts.grpo_local_scoring import score_validation_candidates

        config_sha = sha256(args.config)
        stop = cfg["stopping"]
        resume_from = None
        if args.resume:
            manifest = RunManifest.load(run_dir / "run-manifest.json", mirror)
            d = manifest.data
            if d["config_sha256"] != config_sha:
                raise ValueError("config changed since the run started; resume needs the identical config")
            if d["status"] not in {"RUNNING", "FAILED"}:
                raise ValueError(f"run ended with {d['status']}; it is not resumable")
            resume_from = latest_verified_checkpoint(run_dir / "trainer")
            done = int(resume_from.name.split("-")[1]) if resume_from else 0
            for stale in (run_dir / "trainer").glob("checkpoint-*"):  # unsealed / newer partial saves
                if int(stale.name.split("-")[1]) > done:
                    shutil.rmtree(stale)
            d["evaluations"] = [e for e in d["evaluations"] if e["step"] <= done]
            d.setdefault("resume_history", []).append({"from_step": done, "at": now()})
            d["status"] = "RUNNING"
            d.pop("stop_reason", None)
            last = d["evaluations"][-1] if d["evaluations"] else None
            plateau = ValidationPlateau(last["best_solved"] if last else parent["solved"], 32, stop["patience"],
                                        last["best_step"] if last else 0,
                                        last["checks_without_improvement"] if last else 0)
        else:
            run_dir.mkdir(parents=True)
            (run_dir / "evaluations").mkdir()
            plateau = ValidationPlateau(parent["solved"], 32, stop["patience"])
            manifest = RunManifest(run_dir / "run-manifest.json", {
                "schema_version": 2, "status": "RUNNING", "run_id": cfg["run_id"], "seed": cfg["seed"],
                "arm": "E3_GRPO_FRESH_LORA_ON_MERGED_SFT", "config_sha256": config_sha,
                "parent": parent, "parent_model_safetensors_sha256": inputs["model_sha256"],
                "train_jsonl_sha256": cfg["train_jsonl_sha256"], "train_rows": len(rows),
                "prompt_export_sha256": sha256(p["prompt_export"]),
                "sandbox_endpoint": endpoint, "train_policy_sha256": scorer.sandbox.policy.sha256,
                "stopping": stop, "trainer_args": cfg["trainer"], "lora": cfg["lora"],
                "best_step": 0, "best_validation_solved": parent["solved"],
                "selected_checkpoint": str(p["model_dir"]), "evaluations": [], "created_at": now()}, mirror)
        manifest.write()

        set_seed(cfg["seed"])
        tokenizer = AutoTokenizer.from_pretrained(p["model_dir"], local_files_only=True)
        dtype = torch.bfloat16 if cfg["device"] == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(p["model_dir"], torch_dtype=dtype,
                                                     attn_implementation="sdpa", local_files_only=True)
        prompts, filtered = build_prompts(rows, tokenizer, cfg["trainer"]["max_prompt_length"])
        if not prompts:
            raise ValueError("every train prompt exceeds max_prompt_length")
        manifest.data.update(train_prompts_kept=len(prompts), train_prompts_filtered=filtered)
        trainer, reward = make_trainer(model, tokenizer, prompts, cfg, str(run_dir / "trainer"), scorer,
                                       peft_config=LoraConfig(**cfg["lora"]),
                                       reward_workers=cfg["sandbox"].get("reward_workers", 1),
                                       use_cpu=cfg["device"] == "cpu")
        manifest.data["trainable"] = assert_only_lora_trainable(trainer.model)
        validation_policy = resolve(cfg["sandbox"]["validation_policy"])

        def evaluate(live_model, step: int) -> dict:
            candidates = greedy_candidates(live_model, tokenizer, inputs["prompt_rows"],
                                           stop.get("max_new_tokens", 512))
            cpath = run_dir / "evaluations" / f"step-{step}.candidates.jsonl"
            tmp = cpath.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n"
                                   for c in candidates), encoding="utf-8")
            os.replace(tmp, cpath)
            report = score_validation_candidates(p["validation_jsonl"], cpath, validation_policy,
                                                 seed=cfg["seed"], step=step, run_id=cfg["run_id"],
                                                 parent_evaluation_run_id=parent.get("evaluation_run_id") or "")
            rpath = run_dir / "evaluations" / f"step-{step}.json"
            rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if mirror:
                (mirror / "evaluations").mkdir(parents=True, exist_ok=True)
                for f in (cpath, rpath):
                    shutil.copyfile(f, mirror / "evaluations" / f.name)
            print(f"step {step}: validation {report['solved']}/32 (best before {plateau.best_solved})", flush=True)
            return {**report, "report_path": str(rpath)}

        health = HealthMonitor(cfg["trainer"]["generation_batch_size"] // cfg["trainer"]["num_generations"],
                               stop.get("health_window_groups", 100), stop.get("max_truncation", 0.2),
                               stop.get("max_zero_std", 0.9))
        ValidationStopCallback(manifest=manifest, plateau=plateau, interval=stop["evaluation_interval_steps"],
                               evaluate=evaluate, reward=reward, health=health, run_dir=run_dir,
                               mirror=mirror).attach(trainer)
        manifest.write()
        trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
        finish(manifest, cfg["trainer"]["max_steps"], trainer.state.global_step)
        d = manifest.data
        print(f"{d['status']}: {d.get('stop_reason', '')}\nselected: {d['selected_checkpoint']} "
              f"({d['best_validation_solved']}/32 at step {d['best_step']})")
        return 0 if d["status"] in {"VALIDATION_PLATEAU", "SAFETY_HORIZON_REACHED"} else 1
    except Exception as exc:
        if manifest is not None and manifest.data.get("status") == "RUNNING":
            manifest.data["status"] = "FAILED"
            manifest.data["stop_reason"] = f"{type(exc).__name__}: {exc}"
            manifest.write()
        print(f"GRPO refused or failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
