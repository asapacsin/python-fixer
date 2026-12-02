# 04 — GRPO / RLVR implementation contract

## Current run: seed 17 SFT → GRPO

Start from the merged seed 17 SFT continuation at step 25, which solved **19/32**
validation problems (59.38%). Use training seed **17**, freeze the merged weights,
and train a fresh LoRA adapter. The [run config](../configs/grpo-seed17-continuation.json)
pins the model checksum. Use the training split for rewards. The runner,
reward path, stopping rule, health stops, resume and run outcomes are specified in
[Runner contract](#runner-contract-scriptstrain_grpopy) below. Operator steps are in
[04a](04a-grpo-setup.md) and the [launch guide](../docs/grpo-command.md).

Use TRL **0.23.1** `GRPOTrainer`, `GRPOConfig`, PEFT and a callable reward adapter.
This is GRPO with explicit Dr. GRPO loss normalization, not an implementation of
the algorithm from scratch. The inspected version defaults to DAPO; every loss
setting below is explicit. Do not adopt a newer API without a versioned decision,
compatibility tests and updated experiment identity.

## Initialization and trainer API

E2 loads the selected E1 adapter into the same pinned BF16 base and resumes its
trainable LoRA parameters with a **new** RL optimizer/scheduler. It is not SFT
optimizer continuation. E3 creates a fresh LoRA adapter with the same rank/targets
on the base. The seed-17 continuation defined in
`configs/grpo-seed17-continuation.json` uses a fresh LoRA over the selected
merged seed-17 SFT checkpoint (19/32 validation), with the merged model frozen.
This is E3-style initialization over the SFT policy; do not load or update the
original SFT adapter separately. Avoid double wrapping an already PEFT-wrapped model. `GRPOTrainer`
receives `model`, `processing_class=tokenizer`, `args=GRPOConfig(...)`, a training
dataset and `reward_funcs=[behavior_reward]`. Dataset rows contain `prompt` plus
opaque `problem_id`; `remove_unused_columns=False` preserves reward metadata.

Render string prompts using exactly the SFT/evaluation template and Qwen3
`enable_thinking=False`; do not feed conversational rows through a default
thinking-enabled chat-template path. Assert the prompt token prefix matches E0/E1.
`behavior_reward(prompts, completions, problem_id, **kwargs)` returns one finite
float per generated completion, in trainer order. Test metadata expansion and
group alignment with repeated problem IDs. No caller-provided tests or shell
execution. The reward callback may score candidates in parallel (bounded by the sandbox
concurrency of 4) but must return rewards in trainer order.

## Batches and sampling

[grpo.json](../configs/grpo.json): one device, microbatch **1 completion**,
accumulation 16, generation batch 16 completion sequences, `num_generations=4`.
Thus 4 distinct prompts × 4 candidates per generation/update window, **not** 16
prompts × 4 candidates. TRL's repeat sampler supplies grouped replicas; do not
manually duplicate the dataset. `generation_batch_size=16` implies
`steps_per_generation=16` on this device; do not set both fields. Generation batch
must be divisible by G and by device microbatch × world size. For G=8, the same
16-completion budget gives two prompts/group window; this ablation changes prompt
diversity and must be reported. Do not pass an `eval_dataset` to the Trainer, which avoids
its separate eval-batch divisibility requirements. Validation runs in a Trainer callback
(see the runner contract).

Temperature .7, top_p .8, top_k 20; max prompt 1536 and completion 512 tokens,
one response per sampler replica, EOS from the pinned tokenizer. Filter source
prompts exceeding 1536 before dataset freeze; never left-truncate away behavior.
Primary LR=5e-6, 10 warmup steps then constant LR, one update reuse
(`num_iterations=1`), gradient checkpointing, BF16, no vLLM. These are unverified
starting values, not optimized claims. Log requested and observed counts to
catch an incorrect effective batch calculation.

The original `grpo.json` experiment uses 500 updates. The current seed 17
continuation uses the validation stopping rule above.

## Objective and relative advantages

For prompt q and candidates i=1..G with scalar rewards r_i, let
`mu=mean(r)` and `s=sqrt(sum((r_i-mu)^2)/(G-1))` (sample standard deviation).
With `scale_rewards="group"`, TRL computes `A_i=(r_i-mu)/(s+1e-4)` and broadcasts
the sequence advantage over valid completion tokens. It logs near-zero std groups.
For policy ratio `rho_it=exp(log pi_theta(y_it|q,y_<t)-log pi_old(...))`, minimize

`L = -1/(B*Lmax) sum_i sum_t mask_it [min(rho_it*A_i,
clip(rho_it,0.8,1.2)*A_i) - beta*KL_it]`.

This states single-device Dr. GRPO normalization; TRL handles accumulation scaling.
`importance_sampling_level="token"`, `epsilon=.2`, `epsilon_high=.2`,
`loss_type="dr_grpo"`, `num_iterations=1`. For one on-policy update the old log
probabilities may be current detached log probabilities in this version; clipping
can be inactive initially. Do not imply PPO-style multiple updates occurred.
Masks exclude padding; `mask_truncated_completions=True` excludes unfinished
responses from loss, with truncation metrics still counted as failed attempts.

Primary `beta=0.0`: no reference model, reducing memory. Optional beta=.01
ablation freezes the **exact arm initialization**, including E1 adapter for E2.
With KL enabled, verify TRL PEFT reference handling: disabling adapters would
compare E2 to the base, not its SFT initializer. Use a separately frozen copy or
a supported named reference adapter, prove unchanged weights and correct logits
in smoke tests, and budget memory. KL estimator in this version is
`exp(log pi_ref-log pi_theta)-(log pi_ref-log pi_theta)-1` per valid token.

## Degenerate rewards and failures

All fail or all pass with equal rewards => A=0; do not synthesize positive labels,
resample until success or drop hard prompts silently. With beta=0 and no other
nonzero groups, the policy gradient contribution is zero. With beta>0 KL can
still update. Mixed failure statuses can have different penalties; otherwise equal
partial rewards are also zero-variance. Log fraction of zero-std, all-pass and
all-fail groups separately. No adaptive difficulty filtering in the primary arm.

Compile errors, invalid output, timeouts and disallowed operations follow
[reward v1](05-reward-engine.md). A regression yields zero behavior reward even
if some formerly failing tests are repaired. Sandbox INTERNAL_ERROR is not a
candidate failure: retry boundedly then checkpoint and mark BLOCKED.

## Stability, stopping and evidence

Record reward histograms, success rate, group std, advantages, truncation, lengths,
KL (when enabled), clip ratios, finite gradients, effective prompts/completions,
entropy if available, throughput and sandbox latency. Abort immediately on NaN,
source/test isolation violation or corrupt checkpoint. Pause for diagnosis if
truncation >20% or >90% zero-std groups over 100 consecutive groups. This is a
preregistered operational stop, not evidence of learning. Resume only under a
new versioned config if policy settings change. Do not preferentially stop E3
because it looks worse; report early-stop budget and reason.

M4 preflight: two prompts × four candidates then 2–5 real optimizer steps, verify
reward order/count, nonzero finite gradients for a mixed group, zero advantage
for equal groups, policy weight change and full checkpoint/reload.
Never use test rewards or held-out results for training or checkpoint selection.

## Runner contract (`scripts/train_grpo.py`)

The seed-17 continuation and later GRPO runs use this runner. The core logic is in
`src/python_fixer/training/grpo_run.py`. Each item below is a requirement, followed by its test or evidence.

### Process model and reward path

One process on the GPU node, with no reward service, listening port, port forward, subprocess
evaluator or second model load ([ADR-005](../docs/adr/005-grpo-direct-docker-scoring.md)).
The reward callback extracts each completion strictly (spec 03/05) and scores valid modules
through the in-process Gateway over the **train registry only**. The Gateway runs each candidate in a fresh
`runsc` container on the CPU guest, reached by the Docker CLI through the configured
`ssh://` Docker context. A local endpoint is refused unless the config sets `allow_local`
(CPU smoke only). `DOCKER_HOST` is cleared so it cannot override the context.

The train registry is `verification/evidence/m1-v9-train-reverified/`: all 391 v9 train rows,
re-verified (3 repeats) under the current sandbox policy hash. Any change to the sandbox
runner code changes that hash. The Gateway then refuses every row, and the registry must be re-verified
with `scripts/reverify_train_subset.py` before training. Before the first update the runner
requires reward **1.0** for a known-good train reference and **0.0** for its bug.

### Inputs, refused before any update

| Input | Requirement |
|---|---|
| Merged SFT model | `model.safetensors` SHA-256 equals `model_sha256`; `tokenizer.json` present; no downloads |
| Train registry | SHA-256 equals `train_jsonl_sha256`; train rows only |
| Validation | LF-normalized SHA-256 equals the frozen v9 validation hash |
| Prompt export | Frozen 32-row prompt-only export (hash, field allowlist, order) |
| Parent | `parent.solved/seed/step/evaluation_run_id` equal the parent report; same prompt export and tokenizer |
| Storage | New `run_dir` (refuse if it exists, except with `--resume`); mirror on a different filesystem |
| Device | BF16-capable CUDA (registered run); `cpu` only with `bf16=false` |
| Config | `save_steps` = validation interval; `save_total_limit` null; 32 validation problems |

`--check` performs all of the above, including the sandbox controls, then exits without training.

### Validation checks and stopping rule

Let `I` = `evaluation_interval_steps` (30), `best` = parent solved (19), `patience` = 1.

1. At every optimizer step `k` with `k mod I = 0`, the Trainer writes a full resumable checkpoint.
2. The callback writes a SHA-256 manifest for the checkpoint last (sealing it) and copies it to the mirror with a
   verified read-back. It then records the checkpoint in the run manifest.
3. It greedily decodes the 32 validation prompts with the **live** policy in the same process.
   It uses the parent's protocol exactly: one prompt at a time, `do_sample=False`, 512 new tokens,
   `enable_thinking=False`, the pinned EOS and pad tokens, and decoded text with `<|endoftext|>` removed. It scores them in the sandbox under
   `configs/sandbox-validation-extended.json` (60 s wall / 30 s CPU, policy `ef57d864…`).
4. `runs.ValidationPlateau` applies the rule: `solved ≥ best + 1` is an improvement. It sets `best`, selects
   this checkpoint and continues. Otherwise the run stops (`VALIDATION_PLATEAU`) after `patience` non-improving checks,
   and the earlier best stays selected: the parent if no check improved. Ties go to the earlier checkpoint.
5. The stop takes effect through `control.should_training_stop` in `on_save`. No further update runs after a
   stopping check.

`max_steps` (999,990) is only a defensive horizon. Reaching it records `SAFETY_HORIZON_REACHED`,
not a plateau. One additional solve is a selection threshold, not a significance claim.

### Health stops (checked on every Trainer log, before that step's validation check)

| Condition | Status |
|---|---|
| Non-finite `loss` or `grad_norm` | `FAILED_NON_FINITE` |
| Mean `completions/clipped_ratio` > 0.20 over the last 100 groups (25 updates at 4 groups/update) | `PAUSED_FOR_DIAGNOSIS` |
| Zero-std groups > 90% of the last 100 groups (reward ledger) | `PAUSED_FOR_DIAGNOSIS` |
| Sandbox unavailable, `INTERNAL_ERROR` after bounded retries, non-finite or contradictory reward | `FAILED` (exception; never a reward) |

A paused run is not resumable under the same config. Changing policy settings requires a new
versioned config and run ID.

### Resume

`--resume` requires an existing run manifest with status `RUNNING` or `FAILED` and the
byte-identical config (same SHA-256). It restores model, optimizer, scheduler, RNG and Trainer state from the
newest **sealed** checkpoint, and deletes newer unsealed partial saves. It drops evaluation records after
that step and rebuilds the plateau state from the last kept record. If the run stopped between sealing a
checkpoint and finishing its validation check, `on_train_begin` runs that check before any further update.
Metrics logged after the resume point are kept, so a redone step appears twice in `training-metrics.jsonl`.

### Run outputs

`run_dir/run-manifest.json` (mirrored, written atomically after every state change) records the run ID, config SHA-256,
parent identity and model SHA-256, train registry SHA-256, sandbox endpoint and policy hash, trainer and LoRA args,
trainable-parameter counts, checkpoints, every validation decision (step, solved, best before,
improved, checks without improvement), `best_step`, `best_validation_solved`, `selected_checkpoint`, resume
history, `status` and `stop_reason`. `training-metrics.jsonl` holds every Trainer log, `reward-ledger.jsonl` every
reward group (rewards, zero-std, all-pass, all-fail), and `evaluations/step-K.{candidates.jsonl,json}` every
validation check. Terminal statuses: `VALIDATION_PLATEAU` and `SAFETY_HORIZON_REACHED` (exit 0);
`PAUSED_FOR_DIAGNOSIS` and `FAILED_NON_FINITE` (exit 1); `FAILED` or refused (exit 2).

### Verification status

| Gate | Status | Evidence |
|---|---|---|
| Stop rule, best selection, sealing, mirror, resume-before-update, health stops, reward order | PASS (CPU, real TRL Trainer, tiny model) | `tests/test_grpo_run.py` |
| Config guards, local-endpoint refusal | PASS | `tests/test_grpo_run.py` |
| End to end: real Qwen3-0.6B, real `runsc`, plateau stop; SIGKILL then `--resume` | PASS (CPU) | `verification/evidence/grpo-cpu-smoke/` |
| Train registry valid under current policy (391/391) | PASS | `verification/evidence/m1-v9-train-reverified/` |
| BF16 GPU run, remote `ssh://` guest, 30-step checks on the merged SFT parent | NOT_VERIFIED | needs the GPU node and CPU guest |
