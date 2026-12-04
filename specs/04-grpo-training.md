# 04 — GRPO / RLVR implementation contract

## Current run: seed 17 SFT → GRPO

The Docker-free placement in [ADR-006](../docs/adr/006-docker-free-wasi-rewards.md)
supersedes prior remote-worker and Docker transport for this run. Settings live
in `scripts/train_grpo.py`; rewards and validation use local capability-limited
WebAssembly only. No training-time IP/port connection is used. Record every
optimizer step. Training samples stochastic groups; greedy decoding below is
only for validation checkpoint comparison.

Start from the merged seed 17 SFT continuation at step 25, which solved **19/32**
validation problems (59.38%). Use training seed **17**, freeze the merged weights,
and train a fresh LoRA adapter. The [run config](../configs/grpo-seed17-continuation.json)
pins the model checksum. Use the training split for rewards.

Save a resumable checkpoint every **30 optimizer steps** and score it on the
same 32 validation problems with the parent's decoding and scoring settings.
At step 30, **20/32 or higher** becomes the new best and earns another block.
At **19/32 or lower**, stop and select the SFT parent. At each later check,
continue only if the checkpoint solves at least one more problem than the best
so far. On a tie or decline, keep the earlier best. One additional solve is the
checkpoint selection threshold, not a claim of statistical significance.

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
execution. Reward callback may batch remote requests but must preserve order.

## Batches and sampling

[grpo.json](../configs/grpo.json): one device, microbatch **1 completion**,
accumulation 16, generation batch 16 completion sequences, `num_generations=4`.
Thus 4 distinct prompts × 4 candidates per generation/update window, **not** 16
prompts × 4 candidates. TRL's repeat sampler supplies grouped replicas; do not
manually duplicate the dataset. `generation_batch_size=16` implies
`steps_per_generation=16` on this device; do not set both fields. Generation batch
must be divisible by G and by device microbatch × world size. For G=8, the same
16-completion budget gives two prompts/group window; this ablation changes prompt
diversity and must be reported. Keep evaluation outside Trainer initially to avoid
its separate eval-batch divisibility requirements.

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
for equal groups, policy weight change and full checkpoint/reload. The seed-17
continuation saves resumable full Trainer state every 30 optimizer updates and
evaluates the same 32 validation prompts after each such block. Its registered
stopping rule counts one additional solved problem (1/32, 3.125 percentage
points) over the best score as an improvement; one 30-step check without
improvement stops training. Keep the parent 19/32 score and each aggregate
evaluation record with the run manifest. The existing aggregate evaluator does
not attest the merged SFT parent model SHA, so the local manifest and per-check
records must bind that SHA. The runner uses a 999,990-update defensive horizon;
reaching it while still improving is recorded as a safety stop, not a plateau.
Never use test rewards or held-out results for training or checkpoint selection.
