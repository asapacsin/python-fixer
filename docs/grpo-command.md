# Run seed 17 GRPO

One process, one command, from the checkout on the GPU node:

```sh
python scripts/train_grpo.py            # train
python scripts/train_grpo.py --check    # verify inputs, sandbox controls and GPU, then exit
python scripts/train_grpo.py --resume   # continue an interrupted run from its last sealed checkpoint
```

## What it does

1. **Verifies inputs.** Merged SFT weights SHA-256, train reward registry SHA-256, frozen v9 validation
   file, prompt export, and the parent report (19/32, seed 17, step 25). It also checks that the mirror is on another filesystem.
2. **Scores candidates without a service.** The Docker CLI runs each candidate in `runsc`, using the Docker context
   named in `sandbox.docker_context`. That context must point at the separate CPU guest over SSH
   (`docker context create python-fixer-cpu --docker host=ssh://USER@CPU_GUEST`). There is no reward
   server, port forward, mTLS endpoint or helper process. A non-SSH (local) endpoint is refused unless the config sets
   `allow_local` (CPU smoke only). Before training, the script requires reward 1.0 for a known-good train fix and 0.0 for a known bug.
3. **Optimizes** with TRL 0.23.1 `GRPOTrainer` (Dr. GRPO loss, beta 0, AdamW, LR 5e-6 constant after
   10 warmup steps) on a fresh LoRA over the frozen merged SFT model. Each update uses 4 prompts x 4 candidates. Reward
   scoring runs 4 sandboxes in parallel, preserving order.
4. **Stops on validation.** Every 30 updates the Trainer writes a resumable checkpoint. The callback seals it with a SHA-256
   manifest and mirrors it. It then greedily decodes the 32 validation prompts with the *live* policy in the same process,
   using the parent's exact protocol, and scores them in the sandbox under the 60 s / 30 s validation policy. A check at least +1 solved
   over the best (initially 19) continues; the first check that is not stops training (`VALIDATION_PLATEAU`).
   The run manifest's `selected_checkpoint` is the best checkpoint, or the parent if no check improved.
5. **Health stops** (spec 04) end the run early. A non-finite loss or gradient norm records `FAILED_NON_FINITE`. Truncation above 20% or
   zero-std groups above 90% over 100 groups records `PAUSED_FOR_DIAGNOSIS`.

`--resume` restores the Trainer state, optimizer, scheduler and RNG from the newest *sealed* checkpoint and
deletes newer unsealed partial saves. If the run was interrupted between a checkpoint and its validation check,
it runs that check before any further update.

## Requirements on the node

- The checkout, the merged SFT model directory from the config, a BF16 CUDA GPU, and `requirements-train.lock`.
- The Docker CLI with the `python-fixer-cpu` context. The CPU guest needs `runsc` with cgroups enforced and the pinned
  image `python@sha256:07d48240…`.
- The train registry `verification/evidence/m1-v9-train-reverified/` is verified under the current sandbox code.
  The Gateway refuses rows whose verification policy hash differs from the running sandbox.

## CPU smoke (this repository's verification)

`configs/grpo-cpu-smoke.json` runs the same script on CPU with base Qwen3-0.6B, local `runsc`, two checks two updates apart, and
96-token completions. It proves the wiring end to end (real model, real sandbox, real checkpoints, stop rule),
not learning. Evidence is in `verification/evidence/grpo-cpu-smoke/`.
