# GRPO runner CPU smoke (2026-12-02)

Real `scripts/train_grpo.py` on CPU: base Qwen3-0.6B (`model.safetensors` f47f7117…), local gVisor `runsc`
(release-20261109.0), re-verified v9 train registry, frozen v9 validation, 96-token completions, check every 2 updates.
This proves the wiring, not learning. The base model fences every answer, so all train groups were zero-std and the loss was 0.

- `plateau-run/` uses `configs/grpo-cpu-smoke.json` (parent 2/32). Steps 1–2 ran with sandbox-scored rewards.
  The step-2 checkpoint was sealed and greedily evaluated in-process on 32 validation problems (2/32), giving `VALIDATION_PLATEAU`
  and keeping the parent selected. Exit 0.
- `resume-run/` uses `config.json` (parent 1/32, horizon 4). The step-2 check scored 2/32, an improvement.
  The process was SIGKILLed after step 3, then restarted with `--resume`. It restored sealed `checkpoint-2`, redid step 3
  (so step 3 appears twice in the metrics), checked step 4 (2/32, no gain), recorded `VALIDATION_PLATEAU` and selected `checkpoint-2`. Exit 0.

Not verified: a GPU run, the BF16 path, and a remote SSH Docker context.
