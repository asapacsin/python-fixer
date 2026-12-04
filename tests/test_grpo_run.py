"""GRPO run control on CPU: real TRL GRPOTrainer + tiny model, scripted validation scores.

Covers the plateau stop, the selected checkpoint, sealed checkpoints, resume of a checkpoint
whose validation never ran, health stops, in-process greedy candidates and parallel reward order.
"""
import json
import math
import sys
import random
import tempfile
import time
import unittest
from pathlib import Path

from training_fixtures import ROOT, training_available, train_rows, tiny_tokenizer, tiny_model, cpu_config

sys.path.insert(0, str(ROOT))
GRPO = json.loads((ROOT / "configs/grpo.json").read_text())
SFT = json.loads((ROOT / "configs/sft.json").read_text())
INTERVAL = 2


@unittest.skipUnless(training_available(), "training stack not installed")
class GRPORunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from python_fixer.training import grpo, grpo_run, runs
        cls.grpo, cls.gr, cls.runs = grpo, grpo_run, runs
        cls.tok = tiny_tokenizer()
        cls.prompts, _ = grpo.build_prompts(train_rows(), cls.tok, 1536)

    def _trainer(self, out, scorer, max_steps=20):
        from peft import LoraConfig
        overrides = dict(max_steps=max_steps, per_device_train_batch_size=4, generation_batch_size=4,
                         num_generations=4, max_completion_length=8, learning_rate=1e-2, warmup_steps=0,
                         save_steps=INTERVAL, save_total_limit=None, use_cpu=True, logging_steps=1,
                         mask_truncated_completions=False)
        return self.grpo.make_trainer(tiny_model(self.tok, seed=5), self.tok, self.prompts[:4], cpu_config(GRPO),
                                      str(out / "trainer"), scorer, peft_config=LoraConfig(**SFT["lora"]),
                                      **overrides)

    def _attach(self, trainer, reward, d, scores, parent=10, manifest=None, plateau=None, window=1000,
                fail_at=None, interval=INTERVAL):
        seen = []

        def evaluate(model, step):
            seen.append(step)
            if step == fail_at:
                raise RuntimeError("evaluator crashed")
            return {"split": "validation", "step": step, "problems": 32, "solved": scores[step]}

        manifest = manifest or self.gr.RunManifest(d / "run-manifest.json", {
            "status": "RUNNING", "best_step": 0, "best_validation_solved": parent,
            "selected_checkpoint": "PARENT", "evaluations": []}, d / "mirror")
        plateau = plateau or self.runs.ValidationPlateau(parent, 32, patience=1)
        self.gr.ValidationStopCallback(
            manifest=manifest, plateau=plateau, interval=interval, evaluate=evaluate, reward=reward,
            health=self.gr.HealthMonitor(1, window), run_dir=d, mirror=d / "mirror").attach(trainer)
        return manifest, seen

    def mixed(self, pid, src):
        return float(len(src) % 3) / 2, {}

    def test_improve_then_plateau_stops_and_selects_best(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            trainer, reward = self._trainer(d, self.mixed)
            m, seen = self._attach(trainer, reward, d, {2: 11, 4: 12, 6: 12, 8: 30})
            trainer.train()
            self.assertEqual(seen, [2, 4, 6])
            self.assertEqual(trainer.state.global_step, 6)
            self.assertEqual(m.data["status"], "VALIDATION_PLATEAU")
            self.assertEqual((m.data["best_step"], m.data["best_validation_solved"]), (4, 12))
            self.assertEqual(Path(m.data["selected_checkpoint"]).parts[-2:], ("mirror", "checkpoint-4"))
            for step in (2, 4, 6):
                self.assertTrue(self.runs.verify_checkpoint(d / "trainer" / f"checkpoint-{step}"))
                self.assertTrue(self.runs.verify_checkpoint(d / "mirror" / f"checkpoint-{step}"))
            on_disk = json.loads((d / "mirror" / "run-manifest.json").read_text())
            self.assertEqual(on_disk["status"], "VALIDATION_PLATEAU")
            self.assertTrue((d / "reward-ledger.jsonl").read_text())

    def test_first_check_without_improvement_keeps_parent(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            trainer, reward = self._trainer(d, self.mixed)
            m, seen = self._attach(trainer, reward, d, {2: 10})
            trainer.train()
            self.assertEqual((seen, trainer.state.global_step), ([2], 2))
            self.assertEqual((m.data["status"], m.data["best_step"], m.data["selected_checkpoint"]),
                             ("VALIDATION_PLATEAU", 0, "PARENT"))
            self.assertEqual(m.data["latest_step"], trainer.state.global_step)

    def test_exact_30_step_check_stops_on_tie_and_logs_every_step(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            trainer, reward = self._trainer(d, self.mixed, max_steps=31)
            trainer.args.save_steps = 30
            manifest, seen = self._attach(trainer, reward, d, {30: 19}, parent=19, interval=30)
            trainer.train()
            self.assertEqual((seen, trainer.state.global_step), ([30], 30))
            self.assertEqual(manifest.data["selected_checkpoint"], "PARENT")
            self.assertEqual(manifest.data["status"], "VALIDATION_PLATEAU")
            self.assertTrue(self.runs.verify_checkpoint(d / "trainer/checkpoint-30"))
            records = [json.loads(line) for line in (d / "training-metrics.jsonl").read_text().splitlines()]
            self.assertTrue(set(range(1,31)) <= {r["step"] for r in records})

    def test_training_generation_samples_instead_of_greedy(self):
        with tempfile.TemporaryDirectory() as t:
            trainer, _ = self._trainer(Path(t), self.mixed)
            generation = trainer.generation_config
            self.assertTrue(generation.do_sample)
            self.assertEqual((generation.temperature, generation.top_p, generation.top_k), (0.7, 0.8, 20))

    def test_resume_evaluates_checkpoint_whose_check_never_ran(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            scores = {2: 11, 4: 12, 6: 13, 8: 13}
            trainer, reward = self._trainer(d, self.mixed)
            m, _ = self._attach(trainer, reward, d, scores, fail_at=4)
            with self.assertRaisesRegex(RuntimeError, "evaluator crashed"):
                trainer.train()
            ckpt = self.runs.latest_verified_checkpoint(d / "trainer")
            self.assertEqual(ckpt.name, "checkpoint-4")  # sealed before the evaluation crashed
            last = m.data["evaluations"][-1]
            plateau = self.runs.ValidationPlateau(last["best_solved"], 32, 1, last["best_step"],
                                                  last["checks_without_improvement"])
            trainer, reward = self._trainer(d, self.mixed)
            m2, seen = self._attach(trainer, reward, d, scores, manifest=m, plateau=plateau)
            trainer.train(resume_from_checkpoint=str(ckpt))
            self.assertEqual(seen, [4, 6, 8])
            self.assertEqual([e["step"] for e in m2.data["evaluations"]], [2, 4, 6, 8])
            self.assertEqual((m2.data["status"], m2.data["best_step"]), ("VALIDATION_PLATEAU", 6))

    def test_all_equal_rewards_pause_for_diagnosis(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            trainer, reward = self._trainer(d, lambda pid, src: (0.0, {}))
            from unittest import mock
            with mock.patch.object(self.grpo, "INVALID_OUTPUT_REWARD", 0.0):
                m, seen = self._attach(trainer, reward, d, {2: 11}, window=3)
                trainer.train()
            self.assertEqual(m.data["status"], "PAUSED_FOR_DIAGNOSIS")
            self.assertEqual(trainer.state.global_step, 3)
            self.assertEqual(seen, [2])  # health stop at step 3 happens before the next check

    def test_health_monitor_rules(self):
        h = self.gr.HealthMonitor(groups_per_step=4, window_groups=8, max_truncation=0.2)
        self.assertEqual(h.observe_log({"loss": math.nan})[0], "FAILED_NON_FINITE")
        self.assertIsNone(h.observe_log({"completions/clipped_ratio": 0.5}))  # window not full yet
        self.assertEqual(h.observe_log({"completions/clipped_ratio": 0.5})[0], "PAUSED_FOR_DIAGNOSIS")
        h = self.gr.HealthMonitor(groups_per_step=4, window_groups=8)
        h.observe_groups([{"zero_std": True}] * 7 + [{"zero_std": False}])
        self.assertIsNone(h.observe_log({}))  # 7/8 = 0.875 <= 0.9

    def test_greedy_candidates_format_and_restores_training_mode(self):
        from scripts.export_sft_validation_prompts import parse_prompt_export
        rows = parse_prompt_export((ROOT / "configs/grpo-validation-prompts.jsonl").read_bytes())[:2]
        model = tiny_model(self.tok)
        model.train()
        out = self.gr.greedy_candidates(model, self.tok, rows, max_new_tokens=4)
        self.assertTrue(model.training)
        self.assertEqual([c["problem_id"] for c in out], [r["problem_id"] for r in rows])
        self.assertEqual(set(out[0]), {"problem_id", "completion", "candidate_sha256", "generated_tokens",
                                       "generation_ms", "finish_reason"})
        self.assertLessEqual(out[0]["generated_tokens"], 4)

    def test_parallel_reward_preserves_order(self):
        def scorer(pid, src):
            time.sleep(random.random() / 50)
            return float(src.count("x")) / 10, {}
        sources = ["def f():\n    return '" + "x" * i + "'\n" for i in range(8)]
        reward = self.grpo.BehaviorReward(scorer, 4, workers=4)
        self.assertEqual(reward(["p"] * 8, sources, ["a"] * 4 + ["b"] * 4), [i / 10 for i in range(8)])


if __name__ == "__main__":
    unittest.main()


class TrainScriptGuardTests(unittest.TestCase):
    """scripts/train_grpo.py guards that need no model or sandbox."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_grpo", ROOT / "scripts/train_grpo.py")
        cls.tg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tg)

    def cfg(self, **changes):
        cfg = json.loads((ROOT / "configs/grpo-seed17-continuation.json").read_text())
        for key, value in changes.items():
            section, _, field = key.partition("__")
            if field:
                cfg[section][field] = value
            else:
                cfg[key] = value
        return cfg

    def load(self, cfg):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(cfg, f)
        try:
            return self.tg.load_config(Path(f.name))
        finally:
            Path(f.name).unlink()

    def test_registered_config_loads(self):
        cfg = self.load(self.cfg())
        self.assertEqual(cfg["stopping"]["evaluation_interval_steps"], 30)
        self.assertEqual(cfg["sandbox"]["backend"], "wasi")
        self.assertNotIn("reward", cfg)

    def test_defaults_are_embedded_and_do_not_read_a_config_file(self):
        from unittest import mock
        with mock.patch.object(Path, "read_text", side_effect=AssertionError("unexpected config read")):
            cfg = self.tg.load_config()
        self.assertEqual(cfg, self.cfg())
        cfg["trainer"]["temperature"] = 0
        self.assertEqual(self.tg.load_config()["trainer"]["temperature"], 0.7)

    def test_config_guards(self):
        for bad in (self.cfg(trainer__save_steps=25), self.cfg(trainer__save_total_limit=3),
                    self.cfg(device="cpu"), self.cfg(stopping__validation_problems=30),
                    self.cfg(run_id="bad id"), self.cfg(sandbox__backend="docker"),
                    self.cfg(trainer__temperature=0), self.cfg(trainer__num_generations=1),
                    self.cfg(trainer__logging_steps=30), self.cfg(sandbox__endpoint="http://localhost:8000")):
            with self.assertRaises(ValueError):
                self.load(bad)

    def test_wasi_preflight_refuses_invalid_reward_controls(self):
        from unittest import mock
        scorer = mock.Mock(side_effect=[(0.0, {}), (0.0, {})])
        row = {"problem_id": "a", "reference_code": "good", "buggy_code": "bad"}
        with mock.patch("scripts.grpo_wasi_scoring.WasiTrainScorer", return_value=scorer), \
                mock.patch("scripts.grpo_wasi_scoring.isolation_preflight"):
            with self.assertRaisesRegex(ValueError, "WASI controls failed"):
                self.tg.check_sandbox(self.cfg(), [row])
