"""GRPO run control (spec 04): in-process validation checks, plateau stop and health stops.

Everything runs inside the TRL/Transformers Trainer loop through one callback:

* every `interval` optimizer steps the Trainer writes a resumable checkpoint; the callback
  seals it (SHA-256 manifest), mirrors it, then evaluates the *live* policy greedily on the
  frozen validation prompts in the same process (no second model load, no subprocess,
  no network service) and scores the candidates through the injected sandbox scorer;
* `runs.ValidationPlateau` decides improvement; on a non-improving check it sets
  `control.should_training_stop`, which the Trainer honours right after `on_save`;
* health stops from spec 04 (non-finite loss/grad norm, truncation >20 % or zero-std
  groups >90 % over 100 consecutive groups) also stop through `should_training_stop`;
* on resume, a checkpoint whose validation check never completed is evaluated in
  `on_train_begin` before any further update.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from transformers import TrainerCallback

from python_fixer.data.models import messages
from .runs import ValidationPlateau, copy_verified_checkpoint, seal_checkpoint

TURN_END_FILLER = "<|endoftext|>"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def greedy_candidates(model, tokenizer, prompt_rows: list[dict], max_new_tokens: int = 512) -> list[dict]:
    """Greedy, one prompt at a time, exactly the SFT-parent protocol (no batching/padding effects)."""
    import torch
    was_training = model.training
    model.eval()
    gen_cfg = model.generation_config
    out = []
    try:
        with torch.inference_mode():
            for row in prompt_rows:
                prompt = tokenizer.apply_chat_template(messages(row), tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                n = inputs.input_ids.shape[1]
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                began = time.perf_counter()
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                           eos_token_id=gen_cfg.eos_token_id,
                                           pad_token_id=gen_cfg.pad_token_id, use_cache=True)
                if model.device.type == "cuda":
                    torch.cuda.synchronize()
                completion = tokenizer.decode(generated[0, n:], skip_special_tokens=False)
                completion = completion.replace(TURN_END_FILLER, "")
                out.append({"problem_id": row["problem_id"], "completion": completion,
                            "candidate_sha256": hashlib.sha256(completion.encode("utf-8")).hexdigest(),
                            "generated_tokens": int(generated.shape[1] - n),
                            "generation_ms": round((time.perf_counter() - began) * 1000, 2),
                            "finish_reason": "eos_or_length"})
    finally:
        if was_training:
            model.train()
    return out


class RunManifest:
    """Atomic JSON run manifest with an optional verified mirror copy."""

    def __init__(self, path: Path, data: dict, mirror: Path | None = None):
        self.path, self.data, self.mirror = Path(path), data, mirror

    @classmethod
    def load(cls, path: Path, mirror: Path | None = None) -> "RunManifest":
        return cls(path, json.loads(Path(path).read_text(encoding="utf-8")), mirror)

    def write(self) -> None:
        payload = (json.dumps(self.data, indent=2, allow_nan=False) + "\n").encode("utf-8")
        for target in [self.path] + ([self.mirror / self.path.name] if self.mirror else []):
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, target)


class HealthMonitor:
    """Spec 04 operational stops, evaluated on Trainer logs and the reward ledger."""

    def __init__(self, groups_per_step: int, window_groups: int = 100,
                 max_truncation: float = 0.2, max_zero_std: float = 0.9):
        if groups_per_step <= 0 or window_groups < groups_per_step:
            raise ValueError("invalid health window")
        self.window_groups = window_groups
        self.max_truncation, self.max_zero_std = max_truncation, max_zero_std
        self.truncation = deque(maxlen=max(1, window_groups // groups_per_step))
        self.zero_std = deque(maxlen=window_groups)

    def observe_groups(self, groups: list[dict]) -> None:
        self.zero_std.extend(bool(g["zero_std"]) for g in groups)

    def observe_log(self, logs: dict) -> tuple[str, str] | None:
        for key in ("loss", "grad_norm"):
            value = logs.get(key)
            if value is not None and not math.isfinite(float(value)):
                return "FAILED_NON_FINITE", f"non-finite {key} in Trainer log"
        if "completions/clipped_ratio" in logs:
            self.truncation.append(float(logs["completions/clipped_ratio"]))
        if len(self.zero_std) == self.window_groups:
            frac = sum(self.zero_std) / self.window_groups
            if frac > self.max_zero_std:
                return ("PAUSED_FOR_DIAGNOSIS",
                        f"zero-std groups {frac:.2f} > {self.max_zero_std} over {self.window_groups} groups")
        if len(self.truncation) == self.truncation.maxlen:
            frac = sum(self.truncation) / len(self.truncation)
            if frac > self.max_truncation:
                return ("PAUSED_FOR_DIAGNOSIS",
                        f"truncation {frac:.2f} > {self.max_truncation} over {self.window_groups} groups")
        return None


Evaluator = Callable[[object, int], dict]  # (model, step) -> report with split/step/solved/problems


class ValidationStopCallback(TrainerCallback):
    def __init__(self, *, manifest: RunManifest, plateau: ValidationPlateau, interval: int,
                 evaluate: Evaluator, reward, health: HealthMonitor, run_dir: Path,
                 mirror: Path | None = None):
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.m, self.plateau, self.interval = manifest, plateau, interval
        self.evaluate, self.reward, self.health = evaluate, reward, health
        self.run_dir, self.mirror = Path(run_dir), mirror
        self.trainer = None  # set by attach()
        self.ledger_cursor = 0

    def attach(self, trainer) -> "ValidationStopCallback":
        self.trainer = trainer
        trainer.add_callback(self)
        return self

    # -- helpers ---------------------------------------------------------------
    def _stop(self, control, status: str, reason: str) -> None:
        self.m.data["status"], self.m.data["stop_reason"] = status, reason
        control.should_training_stop = True
        self.m.write()

    def _evaluated_steps(self) -> set[int]:
        return {e["step"] for e in self.m.data["evaluations"]}

    def _check(self, args, state, control) -> None:
        step = state.global_step
        checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
        if not checkpoint.is_dir():
            raise RuntimeError(f"Trainer did not write the expected checkpoint {checkpoint}")
        if not (checkpoint / "checkpoint-manifest.json").exists():
            seal_checkpoint(checkpoint, step)
        record = {"step": step, "local": str(checkpoint)}
        if self.mirror is not None:
            copy_verified_checkpoint(checkpoint, self.mirror / checkpoint.name)
            record["mirror"] = str(self.mirror / checkpoint.name)
        self.m.data.setdefault("checkpoints", [])
        if all(c["step"] != step for c in self.m.data["checkpoints"]):
            self.m.data["checkpoints"].append(record)
        self.m.write()

        report = self.evaluate(self.trainer.model, step)
        if report.get("split") != "validation" or report.get("step") != step:
            raise ValueError("validation report identity mismatch")
        if report.get("problems") != self.plateau.total or report.get("solved") not in range(self.plateau.total + 1):
            raise ValueError("validation report coverage mismatch")
        before = self.plateau.best_solved
        decision = self.plateau.observe(split="validation", step=step, solved=report["solved"])
        self.m.data["evaluations"].append({**decision, "best_before_check": before,
                                           "evaluation_run_id": report.get("evaluation_run_id"),
                                           "report": report.get("report_path"), "timestamp": now()})
        self.m.data.update(best_step=self.plateau.best_step, best_validation_solved=self.plateau.best_solved,
                           checks_without_improvement=self.plateau.checks_without_improvement,
                           latest_step=step)
        if decision["improved"]:
            self.m.data["selected_checkpoint"] = record.get("mirror", record["local"])
        if decision["should_stop"]:
            self._stop(control, "VALIDATION_PLATEAU",
                       f"{self.plateau.patience} validation check(s) without +1 solved over best "
                       f"{self.plateau.best_solved}/{self.plateau.total}")
        else:
            self.m.write()

    # -- Trainer events -------------------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        step = state.global_step
        if step and step % self.interval == 0 and step not in self._evaluated_steps():
            self._check(args, state, control)  # interrupted between checkpoint and evaluation
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.m.data["latest_step"] = state.global_step
        self.m.write()
        if state.global_step % self.interval == 0:
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        with (self.run_dir / "training-metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": state.global_step, "timestamp": now(), "metrics": logs},
                               allow_nan=True) + "\n")
        groups = self.reward.ledger[self.ledger_cursor:]
        self.ledger_cursor = len(self.reward.ledger)
        if groups:
            with (self.run_dir / "reward-ledger.jsonl").open("a", encoding="utf-8") as f:
                for g in groups:
                    f.write(json.dumps({"step": state.global_step, **g}) + "\n")
            self.health.observe_groups(groups)
        verdict = self.health.observe_log(logs)
        if verdict:
            self._stop(control, *verdict)
        return control

    def on_save(self, args, state, control, **kwargs):
        if state.global_step % self.interval == 0 and self.m.data["status"] == "RUNNING":
            self._check(args, state, control)
        return control


def finish(manifest: RunManifest, max_steps: int, global_step: int) -> None:
    if manifest.data["status"] == "RUNNING":
        manifest.data["status"] = "SAFETY_HORIZON_REACHED"
        manifest.data["stop_reason"] = (f"Trainer horizon of {max_steps} updates reached at step {global_step} "
                                        "before a validation plateau; not the registered normal stop")
    manifest.data["finished_at"] = now()
    manifest.write()
