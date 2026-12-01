"""Run the frozen three-seed SFT continuation from one JSON configuration."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (17, 29, 43)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "run_id_prefix", "model_dir", "adapter_dirs", "train_jsonl",
        "prompt_jsonl", "prompt_manifest", "split_audit", "preflight",
        "launch_dir", "mirror_dir", "batch_size", "gradient_accumulation",
        "spend_ceiling_yuan", "hourly_cost_yuan", "evaluator_worker_id", "run_dir_template",
        "validation", "python",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"missing config fields: {', '.join(sorted(missing))}")
    if (type(config["hourly_cost_yuan"]) not in (int, float)
            or not math.isfinite(config["hourly_cost_yuan"]) or config["hourly_cost_yuan"] <= 0):
        raise ValueError("set hourly_cost_yuan to the current provider rate before launching")
    if (type(config["spend_ceiling_yuan"]) not in (int, float)
            or not math.isfinite(config["spend_ceiling_yuan"]) or config["spend_ceiling_yuan"] <= 0):
        raise ValueError("spend_ceiling_yuan must be positive")
    if config["batch_size"] * config["gradient_accumulation"] != 16:
        raise ValueError("batch_size × gradient_accumulation must equal 16")
    if set(map(int, config["adapter_dirs"].keys())) != set(SEEDS):
        raise ValueError("adapter_dirs must specify exactly seeds 17, 29, and 43")
    validation = config["validation"]
    for key in ("model_dir", "prompt_jsonl", "ssh_key", "known_hosts"):
        if not validation.get(key):
            raise ValueError(f"validation.{key} is required")
    return config


def resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def build_remote_command(config: dict, base: Path, *, seed: int, step: int,
                         run_id: str, adapter: Path, output: Path,
                         candidates: Path, parent_eval_id: str | None,
                         dynamic: bool = False) -> list[str]:
    v = config["validation"]
    script = resolve(v.get("script", "scripts/run_sft_validation_remote.py"), ROOT)
    argv = [
        config["python"], str(script), "--model", str(resolve(v["model_dir"], base)),
        "--adapter", str(adapter), "--prompt-data", str(resolve(v["prompt_jsonl"], base)),
        "--candidates", str(candidates), "--output", str(output),
        "--seed", "{seed}" if dynamic else str(seed),
        "--step", "{step}" if dynamic else str(step), "--run-id", run_id,
        "--worker-id", config["evaluator_worker_id"],
        "--ssh-key", str(resolve(v["ssh_key"], base)),
        "--known-hosts", str(resolve(v["known_hosts"], base)),
        "--user", v.get("user", "ubuntu"), "--port", str(v.get("port", 12222)),
    ]
    if parent_eval_id:
        argv.extend(("--parent-evaluation-run-id", parent_eval_id))
    return argv


def run(config_path: Path, *, execute=subprocess.run) -> int:
    config = load_config(config_path)
    base = config_path.resolve().parent
    launch_dir = resolve(config["launch_dir"], base)
    if launch_dir.exists():
        raise FileExistsError(f"launch directory already exists: {launch_dir}")
    launch_dir.mkdir(parents=True)
    started = time.monotonic()
    cap_seconds = config["spend_ceiling_yuan"] / config["hourly_cost_yuan"] * 3600
    record = {
        "schema_version": 1,
        "status": "RUNNING",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "run_id_prefix": config["run_id_prefix"],
        "seeds": list(SEEDS),
        "spend_ceiling_yuan": config["spend_ceiling_yuan"],
        "hourly_cost_yuan": config["hourly_cost_yuan"],
        "billing_status": "ESTIMATED_FROM_OPERATOR_RATE_NOT_PROVIDER_BILLING",
        "seed_runs": [],
    }
    record_path = launch_dir / "launch-record.json"

    def save():
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = record_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, record_path)

    def invoke(argv: list[str], remaining: float, cwd: Path) -> None:
        if remaining <= 60:
            raise TimeoutError("spend ceiling reached; 60 seconds reserved for checkpoint/shutdown")
        execute(argv, cwd=cwd, check=True, timeout=max(1, int(remaining - 60)),
                env={**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + str(ROOT / "src")})

    save()
    try:
        for seed in SEEDS:
            record["current_seed"] = seed
            save()
            run_id = f"{config['run_id_prefix']}-seed{seed}"
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", run_id):
                raise ValueError("run_id_prefix produces an invalid run ID")
            adapter = resolve(config["adapter_dirs"][str(seed)], base)
            parent_out = launch_dir / f"seed-{seed}-parent.json"
            parent_candidates = launch_dir / f"seed-{seed}-parent.candidates.jsonl"
            parent_cmd = build_remote_command(
                config, base, seed=seed, step=0, run_id=run_id,
                adapter=adapter, output=parent_out, candidates=parent_candidates,
                parent_eval_id=None,
            )
            invoke(parent_cmd, cap_seconds - (time.monotonic() - started), ROOT)
            parent = json.loads(parent_out.read_text(encoding="utf-8"))
            train_run_dir = resolve(config["run_dir_template"].format(run_id=run_id), base)
            validation_command = build_remote_command(
                config, base, seed=seed, step=0, run_id=run_id,
                adapter=Path("{adapter}"), output=Path("{output}"),
                candidates=Path("{candidates}"), parent_eval_id="{parent_evaluation_run_id}",
                dynamic=True,
            )
            # The continuation callback formats dynamic {seed}/{step} options;
            # keep --validation-command last because argparse consumes its tail.
            train_cmd = [
                config["python"], str(ROOT / "scripts/run_sft_continuation.py"),
                "--seed", str(seed), "--model-dir", str(resolve(config["model_dir"], base)),
                "--adapter-dir", str(adapter), "--train-jsonl", str(resolve(config["train_jsonl"], base)),
                "--validation-jsonl", str(resolve(config["prompt_jsonl"], base)),
                "--prompt-export-manifest", str(resolve(config["prompt_manifest"], base)),
                "--split-audit-report", str(resolve(config["split_audit"], base)),
                "--preflight-report", str(resolve(config["preflight"], base)),
                "--run-dir", str(train_run_dir), "--parent-solved", str(parent["solved"]),
                "--parent-report", str(parent_out), "--mirror-dir", str(resolve(config["mirror_dir"], base)),
                "--batch-size", str(config["batch_size"]),
                "--gradient-accumulation", str(config["gradient_accumulation"]),
                "--spend-ceiling-yuan", str(config["spend_ceiling_yuan"]),
                "--hourly-cost-yuan", str(config["hourly_cost_yuan"]),
                "--evaluator-worker-id", config["evaluator_worker_id"],
                "--validation-command", *validation_command,
            ]
            remaining = cap_seconds - (time.monotonic() - started)
            # Let the trainer stop and checkpoint before the outer deadline.
            if remaining <= 180:
                raise TimeoutError("insufficient budget for training and checkpoint reserve")
            remaining_budget = (remaining - 120) * config["hourly_cost_yuan"] / 3600
            train_cmd[train_cmd.index("--spend-ceiling-yuan") + 1] = str(remaining_budget)
            invoke(train_cmd, remaining, ROOT)
            manifest_path = train_run_dir / "run-manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError(f"trainer did not write run manifest: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "VALIDATION_PLATEAU":
                raise RuntimeError(
                    f"seed {seed} stopped with {manifest.get('status')}: "
                    f"{manifest.get('stop_reason', 'see run manifest')}"
                )
            record["seed_runs"].append({
                "seed": seed, "run_id": run_id, "parent_solved": parent["solved"],
                "parent_report": str(parent_out), "run_dir": str(train_run_dir),
                "status": manifest["status"],
            })
            save()
        record["status"] = "ALL_SEED_COMMANDS_COMPLETED"
        return_code = 0
    except (Exception, KeyboardInterrupt) as exc:
        record["status"] = "INTERRUPTED_OR_FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
        return_code = 1
    finally:
        record["elapsed_seconds"] = round(time.monotonic() - started, 2)
        record["estimated_spend_yuan"] = round(record["elapsed_seconds"] * config["hourly_cost_yuan"] / 3600, 4)
        save()
    return return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        return run(args.config)
    except Exception as exc:
        print(f"SFT launch refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
