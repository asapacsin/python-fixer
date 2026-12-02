# SFT continuation with validation stopping

Date: 2026-12-01 (Asia/Shanghai); outcome corrected 2026-12-02.
Status: three-seed continuation completed. The first evaluation incorrectly
omitted the parent adapter from the continuation model composition. Corrected
scores and selected weights are recorded in
`reports/evaluations/sft-continuation/training-run-20261201.md`: seed 17 improved
18/32→19/32, seed 29 tied 17/32, and seed 43 improved 17/32→19/32. The step-25
merged models for seeds 17 and 43 are selected; seed 29 remains at its parent.

## Goal and experiment identity

Continue the existing SFT adapters for seeds 17, 29, and 43, selecting each
seed's best checkpoint by validation repair accuracy. The previous 50-update
runs completed a fixed two-epoch budget. Their validation learning curves were
unmeasured, so they do not establish convergence.

For this follow-up, this document supersedes the two-epoch termination rule and
50-step evaluation interval in spec 03. Preserve the original configs and reports
as historical evidence. Create a versioned continuation config before execution.

Use each seed's own SFT adapter, with the pinned Qwen3-0.6B base revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Verify parent adapter SHA-256 values
against the original run manifests before training.

| Seed | Existing adapter directory | Parent SHA-256 |
| --- | --- | --- |
| 17 | `models/qwen3-0.6b-sft-e1-seed17/` | `a9e7892efa7f3a74a4b32eee9375beed66ced49d9af9e8f314c7ca7438710b90` |
| 29 | `models/qwen3-0.6b-sft-e1-seed29/` | `1a0f1ed012e0be7ce1dbf9f2645f1276f40dc9329afe88dcbeec8b2f39cef7db` |
| 43 | `models/qwen3-0.6b-sft-e1-seed43/` | `a2f4366743eb30e4f8e0e8034692012aab1149d20ad84966c11eb74ee6a27bfd` |

The local SFT exports contain the adapter weights and tokenizer. The original
optimizer, scheduler and RNG checkpoints remain unrecovered after node deletion.
Start a fresh optimizer/scheduler from each saved adapter and label the run
`SFT_ADAPTER_CONTINUATION_FRESH_OPTIMIZER`. Record additional steps from zero and
the parent's 50 completed updates separately. If original state is recovered,
record a separate protocol decision before using exact-resume semantics.

## Data and evaluation

- Use the same frozen 391 training rows, 32 validation rows and fixed templates.
  Verify train, validation and test bytes after explicit CRLF-to-LF
  normalization. The canonical hashes are recorded in the frozen v9
  `SHA256SUMS`; historical Windows validation reports may contain the equivalent
  CRLF hash. Record both raw and normalized hashes.
- Training consumes only train rows. The evaluator owns validation references and
  tests. The GPU receives validation prompts for inference and aggregate scores
  for checkpoint selection. Validation references never enter training labels.
  Materialize a separate GPU prompt export using a strict allowlist of only
  `split`, `problem_id`, `behavior`, `signature`, and `buggy_code`. Bind that
  export to the frozen full-validation hash, repair-template hash, ordered ID
  hash, and prompt-export content hash. Reject any extra field, including tests,
  reference code, expected values, or verification payloads. Keep full validation
  rows only on the CPU evaluator.
- Verify split disjointness by problem ID, source function, and clone family.
  Run `scripts/audit_sft_continuation_splits.py` before moving train/validation
  data to the training node; it checks exact normalized code overlap and writes
  only aggregate hashes/counts, never test rows. The runner requires this PASS
  report.
  Preserve tokenizer, template, generation and sandbox policy hashes.
- Evaluate every seed's unchanged starting adapter before any update. Then
  evaluate after every 25 additional optimizer steps using all 32 validation
  problems. Keep every scheduled result, including regressions.
- An existing parent evaluation may serve as the starting score only when it
  covers all 32 validation problems under this exact policy and its adapter,
  training run, model/tokenizer, and split hashes are verified by the evaluation
  evidence itself. Seed-key joins across separate files are not sufficient to
  establish that association. The existing extended E1 reports lack that binding,
  so reevaluate each unchanged parent adapter under this protocol before
  continuation. Results from a different timeout policy are not interchangeable.
- Primary metric is greedy repair pass@1. Use one candidate per problem,
  `enable_thinking=False`, 512 maximum new tokens, and identical extraction.
  Use the previous 60-second wall / 30-second CPU gVisor policy on a separate CPU
  worker. Full repair requires all tests passing with no regression.
  The scorer requires a CPU-only worker identity from its host environment and
  the runner checks that identity in every report. The validation command must
  transfer candidate JSONL to that worker and return an aggregate score report.
- Score all 32 candidates under the same pinned policy. Model-caused timeouts,
  invalid code and test failures count as failures. Infrastructure errors make an
  evaluation invalid and trigger recovery, without consuming stopping patience.
  The evaluator retains per-problem results and returns only aggregate scores,
  failure counts, coverage and provenance hashes to the trainer. Use a dedicated
  forced-command SSH key over a reverse tunnel bound to the training node's
  loopback; pin both SSH host identities and do not publish the evaluator port.
- Freeze the evaluation protocol before training. Validation is used repeatedly
  for model selection. Results are exploratory. The public 30-row test partition
  stays outside this loop; a future sealed claim needs a fresh private test set.

## Training method and efficiency

Reuse Transformers, TRL SFTTrainer and PEFT with completion-only loss, raw code
targets, correct EOS/padding masks, BF16, SDPA, and the existing rank-16 LoRA
targets. Keep the pretrained base frozen and preserve the 2048-token eligibility
limit. Validate masks on a real batch and verify finite, nonzero adapter gradients.

Use AdamW with a proposed continuation learning rate of `2e-5`, constant after
five warmup updates, weight decay `0.01`, gradient clipping `1.0`, and effective
batch size 16. The smaller learning rate is a continuation heuristic whose value
must be assessed through validation. It has no demonstrated optimality here.

At launch, the live CUDA identity matched the PASS preflight: NVIDIA H200,
device 0, UUID `GPU-df1192e5-d6a2-fa39-f2b6-45f5e94ba662`, 150,111,715,328
bytes of VRAM. All seeds used microbatch 4 and gradient accumulation 4 (effective
batch 16), BF16, and the same frozen training rows. The preflight's smoke updates
were separate from the 25 continuation optimizer steps per seed. GPU telemetry
showed the training process using the H200; validation execution remained on the
separate CPU gVisor worker.

## Stopping and checkpoint selection

For each seed independently, initialize `best_solved` from the baseline evaluation
and `checks_without_improvement = 0`.

After each valid 25-step evaluation, compare the integer solved count with the
best count so far. An increase of at least one solved problem is an improvement
(1/32 = 3.125 percentage points). Save the new best and reset patience to zero.
Otherwise increment patience, including when the score ties the best.

Stop normally after **one valid evaluation without a new best**, as requested by
the user on 2026-12-01. A tie or regression stops that seed immediately. This is a practical
early-stopping rule, and establishes stagnation only at the resolution of this
32-problem validation set. Preserve the earliest checkpoint when best scores tie.
If no checkpoint improves on the parent, select the original adapter.

There is no planned 50-step stopping point for this follow-up. Configure the
trainer horizon and learning-rate schedule so a fixed epoch count cannot silently
terminate before patience is exhausted. Infrastructure failures, nonfinite
gradients, data violations, user stop, and an agreed spend ceiling require a
checkpoint and explicit interrupted status. None counts as validation convergence.
If a framework step ceiling is reached while improving, record that interruption
and continue from the verified state under the same protocol and authorized spend.
Freeze the launch spend ceiling before execution; the historical approximately
RMB 100 is a prior project cost estimate, not this follow-up's budget.

## Training record and backups

Run the three seeds through `scripts/train_sft.py --config <launch.json>`.
This entry point scores each unchanged parent, invokes the existing continuation
trainer, and records launch status and commands. It uses the same optimizer,
25-update validation interval, one-check stopping rule and checkpoint format
specified here. It adds no new training algorithm. See `docs/sft-command.md` for
the launch configuration. Writing this entry point does not establish that a
training run has started or that the external evaluator is ready.

Create one immutable run manifest and append-only metrics JSONL per seed.
Record the parent adapter, source commit and working diff hashes, environment,
model/tokenizer/config/data hashes, seed and dataloader settings, device identity,
trainable parameters, optimizer-reset decision, commands and UTC timestamps.

Log additional optimizer step, cumulative examples/tokens, epoch, training loss,
learning rate, gradient norm, memory, throughput, elapsed time and estimated spend.
At every evaluation record solved/32, pass@1, failures by status, regressions,
best step/score, patience, evaluation time and the scoring policy identity.
Retain per-problem evaluation artifacts in controlled storage and publish permitted
aggregate evidence and hashes. Distinguish estimated spend from verified billing.

Save a full checkpoint before each evaluation and at exit, including adapter,
optimizer, scheduler, RNG, trainer and data-order state, tokenizer/config and a
SHA-256 manifest. Use atomic completion markers. Copy it to
`D:/桌面/python-fixer/outputs/sft-validation-continuation/<run-id>/` and verify
every manifest entry locally. Pause updates if a checkpoint cannot be backed up.
The runner requires `--mirror-dir` to be under a mounted persistent volume on a
different filesystem from the training run, then verifies copied manifests and
source evidence by read-back hashes. On this server the persistent volume is
`/.platform/state`; copy the completed run from that volume to the PC over SSH
and verify checkpoint manifests before releasing the volume.
Protect each seed's starting adapter, current best, latest resume checkpoint and
final checkpoint from rotation. Verify save/reload and next-update resume behavior.

Before releasing any node or disk, verify the required full checkpoints on the
PC. A weights-only export does not satisfy this backup requirement. Publish the
selected adapter and reports to GitHub only under the existing artifact policy
and applicable user authorization. Keep optimizer state and secrets outside Git.

## Acceptance and record scope

Implementation owns the continuation runner, versioned config, checkpoint backup
support, the verified parent-report derivation, and focused regression tests.
Record those approved paths and gates in
`verification/contracts/sft-validation-continuation.json` before implementation.
Use at most three retries per recoverable infrastructure operation and diagnose
after two failures. A failed seed remains in the experiment record.

Completion requires all three seeds to have a valid parent evaluation, complete
validation trajectories, explicit stopping reasons, selected adapters, locally
verified full checkpoints and a comparison with their own starting models.
Report each seed and mean/range under the same evaluation policy. An improvement
is an observed result only when supported by those artifacts. Obtain an
independent read-only review of the implementation and acceptance evidence before
declaring it verified. This specification authorizes preparation; launch follows
the user's execution instruction, measured cost estimate and GPU preflight.

## Execution outcome (corrected 2026-12-02)

Each seed completed 25 optimizer steps on H200. The first evaluator loaded the
fresh continuation adapter on the raw base and omitted the parent adapter that
TRL had merged into the training base. Those initial scores (3/32, 2/32, 3/32)
are invalid and superseded. The corrected replay evaluated the composed lineage
under the frozen validation policy: seed 17 scored 19/32 vs parent 18/32; seed
29 scored 17/32 vs parent 17/32; seed 43 scored 19/32 vs parent 17/32. Select
merged step-25 weights for seeds 17 and 43; retain seed 29's original adapter.
The full training checkpoints and optimizer state remain in the local ignored
backup. Merged model exports are copied there as well. A separate recovery smoke
loaded seed 17's full step-25 checkpoint from the PC backup into a fresh H200
process, restored optimizer state and completed an unscored step 26. The test
split was not used for training or checkpoint selection.
