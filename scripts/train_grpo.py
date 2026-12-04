"""GRPO from a merged SFT checkpoint with a fresh LoRA, validation-plateau stop and resume.

    python scripts/train_grpo.py                      # registered seed-17 run
    python scripts/train_grpo.py --check              # inputs, sandbox controls, device; no training
    python scripts/train_grpo.py --resume             # continue from the latest sealed checkpoint

Optimization is TRL 0.23.1 GRPOTrainer (Dr. GRPO loss, AdamW, constant LR after warmup).
Train rewards: every candidate executes in a local capability-limited CPython WebAssembly
instance. No Docker, SSH, TCP, IP address or port is used for rewards. There is no
reward server, port forward or extra process. Validation: every `evaluation_interval_steps`
updates the Trainer checkpoints. The callback then greedily decodes the 32 frozen validation
prompts with the live policy, scores them in the same sandbox and applies the plateau rule
(spec 04): stop at the first check that is not at least +1 solved over the best so far.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
# All settings for the default run live here; no config file is required.
# Sampling is exploratory; these values are not claimed to be optimal.
DEFAULT_CONFIG = {'status': 'PREPARED; NOT_LAUNCHED',
 'run_id': 'python-fixer-grpo-seed17-wasi-v1',
 'seed': 17,
 'model_dir': '/.platform/state/python-fixer-sft-checkpoints/seed-17/selected-merged-step25',
 'model_sha256': 'f55081e7b2860d769ff4e05c641040122b31b3655baa1d9533595f08f3c2c070',
 'train_jsonl': 'verification/evidence/grpo-wasi-v2/train.jsonl',
 'train_jsonl_sha256': '76f1feb3efadea34be25915e099207648534fee252fd636b96219e0716d3405a',
 'validation_jsonl': 'verification/evidence/m1-v9/m1-fixtures-v9/validation.jsonl',
 'prompt_export': 'configs/grpo-validation-prompts.jsonl',
 'parent': {'report': 'verification/evidence/grpo-wasi-v2/parent.json',
            'solved': 19,
            'seed': 17,
            'step': 25,
            'evaluation_run_id': 'b91f1110-67e0-445c-b015-23e7202484d8'},
 'run_dir': '/tmp/python-fixer-grpo-seed17-wasi-v1',
 'checkpoint_mirror': '/.platform/state/python-fixer-grpo/checkpoints',
 'device': 'cuda',
 'sandbox': {'backend': 'wasi',
             'runtime_dir': '/.platform/state/python-fixer-wasi-runtime',
             'reward_workers': 4},
 'stopping': {'evaluation_interval_steps': 30,
              'patience': 1,
              'validation_problems': 32,
              'max_new_tokens': 512,
              'health_window_groups': 100,
              'max_truncation': 0.2,
              'max_zero_std': 0.9},
 'lora': {'r': 16,
          'lora_alpha': 32,
          'lora_dropout': 0.05,
          'bias': 'none',
          'task_type': 'CAUSAL_LM',
          'target_modules': ['q_proj',
                             'k_proj',
                             'v_proj',
                             'o_proj',
                             'gate_proj',
                             'up_proj',
                             'down_proj']},
 'trainer': {'num_generations': 4,
             'per_device_train_batch_size': 1,
             'gradient_accumulation_steps': 16,
             'generation_batch_size': 16,
             'max_prompt_length': 1536,
             'max_completion_length': 512,
             'temperature': 0.7,
             'top_p': 0.8,
             'top_k': 20,
             'learning_rate': 5e-06,
             'lr_scheduler_type': 'constant_with_warmup',
             'warmup_steps': 10,
             'max_steps': 999990,
             'num_iterations': 1,
             'epsilon': 0.2,
             'epsilon_high': 0.2,
             'importance_sampling_level': 'token',
             'loss_type': 'dr_grpo',
             'scale_rewards': 'group',
             'beta': 0.0,
             'mask_truncated_completions': True,
             'bf16': True,
             'gradient_checkpointing': True,
             'use_vllm': False,
             'remove_unused_columns': False,
             'logging_steps': 1,
             'save_steps': 30,
             'save_total_limit': None,
             'report_to': 'none'},
 'source_train_sha256': '3cc3007c724d89692b24573af28f3882aba9407edabc4d07734ad8dfbcc67928'}

LOCKED_VERSIONS = {"torch": "2.8.0", "transformers": "4.56.2", "peft": "0.17.1",
                   "trl": "0.23.1", "accelerate": "1.10.1", "datasets": "4.1.1"}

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


def load_config(path: Path | None = None) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8")) if path else copy.deepcopy(DEFAULT_CONFIG)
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
    sb = cfg["sandbox"]
    if set(sb) != {"backend", "runtime_dir", "reward_workers"} or sb["backend"] != "wasi":
        raise ValueError("sandbox requires local WASI; remote endpoints and Docker settings are forbidden")
    if not isinstance(sb["runtime_dir"], str) or not 1 <= sb["reward_workers"] <= 4:
        raise ValueError("invalid local WASI runtime settings")
    if not 0 < t.get("temperature", 0) or not 0 < t.get("top_p", 0) <= 1 or t.get("top_k", -1) < 0:
        raise ValueError("training requires stochastic sampling: positive temperature, top_p in (0,1], top_k >= 0")
    if t.get("num_generations", 0) < 2 or t.get("loss_type") != "dr_grpo":
        raise ValueError("training requires grouped stochastic generations and Dr. GRPO optimization")
    if t.get("logging_steps") != 1:
        raise ValueError("record every optimizer step (logging_steps=1)")
    return cfg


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
        from scripts.grpo_wasi_scoring import make_sandbox
        if (report.get("model_sha256") != cfg["model_sha256"]
                or report.get("policy_sha256") != make_sandbox(cfg, validation=True).policy.sha256):
            raise ValueError("parent model or WASI validation protocol differs from the prepared baseline")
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
    """Verify local WebAssembly capabilities and known reference/buggy controls."""
    from scripts.grpo_wasi_scoring import WasiTrainScorer, isolation_preflight
    scorer = WasiTrainScorer(rows, cfg)
    isolation_preflight(scorer.sandbox)
    probe = rows[0]
    good = scorer(probe["problem_id"], probe["reference_code"])[0]
    bad = scorer(probe["problem_id"], probe["buggy_code"])[0]
    if good != 1.0 or bad != 0.0:
        raise ValueError(f"WASI controls failed: reference={good} buggy={bad}")
    return scorer, "local-wasi:no-network"


def check_model_setup(cfg, inputs, scorer):
    """Construct the actual BF16/LoRA/GRPO trainer; perform zero optimizer updates."""
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from python_fixer.training.grpo import build_prompts, make_trainer
    from python_fixer.training.sft import assert_only_lora_trainable
    set_seed(cfg["seed"])
    model_dir = inputs["paths"]["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True)
    prompts, filtered = build_prompts(inputs["rows"], tokenizer, cfg["trainer"]["max_prompt_length"])
    if not prompts:
        raise ValueError("no training prompts fit the configured context")
    with tempfile.TemporaryDirectory(prefix="grpo-construction-check-") as temporary:
        trainer, _ = make_trainer(model, tokenizer, prompts, cfg, temporary, scorer,
                    peft_config=LoraConfig(**cfg["lora"]), reward_workers=cfg["sandbox"]["reward_workers"])
        trainable = assert_only_lora_trainable(trainer.model)
        generation = trainer.generation_config
        if not generation.do_sample or any(getattr(generation,k) != cfg["trainer"][k]
                                        for k in ("temperature", "top_p", "top_k")):
            raise ValueError("trainer generation does not match stochastic training settings")
        record = {"status": "PASS", "optimizer_updates": 0, "seed": cfg["seed"],
                  "model_sha256": cfg["model_sha256"], "train_sha256": cfg["train_jsonl_sha256"],
                  "train_prompts": len(prompts), "filtered_prompts": len(filtered),
                  "trainable": trainable, "sampled_training": generation.do_sample,
                  "generation": {k: getattr(generation,k) for k in ("temperature","top_p","top_k")},
                  "checkpoint_interval": cfg["stopping"]["evaluation_interval_steps"],
                  "parent_solved": cfg["parent"]["solved"], "device": cfg["device"],
                  "gpu": torch.cuda.get_device_name(0) if cfg["device"] == "cuda" else None,
                  "train_policy_sha256": scorer.sandbox.policy.sha256}
    destination = resolve(cfg["train_jsonl"]).parent / "launch-check.json"
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="optional override for separately registered smoke runs")
    ap.add_argument("--show-config", action="store_true", help="print built-in settings; no model or training")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    manifest = None
    try:
        cfg = load_config(args.config)
        if args.show_config:
            print(json.dumps(cfg, indent=2))
            return 0
        # All model/data assets must be staged before launch. Disable network integrations.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
        for package, expected in LOCKED_VERSIONS.items():
            actual = importlib.metadata.version(package).split("+")[0]
            if actual != expected:
                raise ValueError(f"{package} version {actual} differs from lock {expected}")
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
            check_model_setup(cfg, inputs, scorer)
            print(f"Checks passed: inputs, sandbox controls via {endpoint}, {cfg['device']} device. No training.")
            return 0

        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        from python_fixer.training.grpo import build_prompts, make_trainer
        from python_fixer.training.grpo_run import (HealthMonitor, RunManifest, ValidationStopCallback,
                                                    finish, greedy_candidates, now)
        from python_fixer.training.runs import ValidationPlateau, latest_verified_checkpoint
        from python_fixer.training.sft import assert_only_lora_trainable
        from scripts.grpo_wasi_scoring import score_validation_candidates

        config_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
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

        def evaluate(live_model, step: int) -> dict:
            candidates = greedy_candidates(live_model, tokenizer, inputs["prompt_rows"],
                                           stop.get("max_new_tokens", 512))
            cpath = run_dir / "evaluations" / f"step-{step}.candidates.jsonl"
            tmp = cpath.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n"
                                   for c in candidates), encoding="utf-8")
            os.replace(tmp, cpath)
            report = score_validation_candidates(p["validation_jsonl"], cpath, cfg,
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
