# SFT continuation run — 2026-12-01 (corrected 2026-12-02)

## Corrected outcome

The initial continuation comparison published on 2026-12-01 was invalid. The
continuation trainer had merged each seed's parent LoRA into the base model and
trained a fresh adapter. The first evaluator then loaded that fresh adapter on
the raw base, omitting the parent adapter from the model lineage. Its reported
3/32, 2/32 and 3/32 results must not be used. The trainer's 25-step checkpoints
and optimizer state remain valid; the evaluator composition was the error.

We replayed evaluation with the correct composition: pinned base + that seed's
parent adapter merged into the base + its step-25 continuation adapter. The
same frozen 32-problem validation set, greedy decoding, prompt template, and
gVisor policy (60-second wall limit, 30-second CPU limit) were used for each
parent and continuation comparison.

| Seed | Parent | Correct step 25 | Change | Improved / regressed |
| --- | ---: | ---: | ---: | ---: |
| 17 | 18/32 (56.25%) | **19/32 (59.38%)** | +1 (+3.125 pp) | 1 / 0 |
| 29 | 17/32 (53.13%) | 17/32 (53.13%) | 0 | 0 / 0 |
| 43 | 17/32 (53.13%) | **19/32 (59.38%)** | +2 (+6.25 pp) | 2 / 0 |
| **Mean** | **52/96 (54.17%)** | **55/96 (57.29%)** | **+3/96 (+3.125 pp)** | — |

Selection follows the per-seed validation rule: promote the continued checkpoint
only when it improves that seed's parent. Seeds 17 and 43 are selected at step
25; seed 29 remains at its original SFT parent. The two selected models have
been exported as full merged weights (parent adapter composed first, then the
step-25 adapter), saved on the server's persistent volume, and copied to the
local ignored backup directory listed below. The unmerged adapters and full
resume checkpoints are retained too.

This is an exploratory comparison on 32 validation problems, so one or two
problems can move the score noticeably. The 30-row test split was not used for
training or checkpoint selection.

## Why the first evaluation was wrong

TRL's PEFT setup merged the loaded parent adapter into the base model before
creating the fresh trainable adapter. Therefore a continuation adapter by itself
is not a standalone delta from the raw base. The initial evaluation omitted the
parent component. The corrected replay explicitly composes both adapters before
scoring. We also fixed the trainer guard to recognize `PeftModel` directly and
pass no new PEFT config when constructing `SFTTrainer` over an existing adapter;
a regression test covers this setup.

## Provenance

- Run: `sft-continuation-20261201`; each seed completed 25 optimizer steps on
  NVIDIA H200, base revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Correct replay aggregates are on the server persistent volume at
  `/.platform/state/sft-composition-replay-dec01/{17,29,43}/aggregate.json`.
  Evaluation IDs: seed 17 `83d31d1a-8783-4fed-90bd-e16d56050db0`; seed 29
  `8cb84a49-7a28-44db-8a7d-06599a042bff`; seed 43
  `1355c79f-c49f-4d35-a0ee-fbcfd526bf83`. All reports bind the same validation
  dataset, prompt export, template, ordered problem IDs and policy hashes.
- Sanitized aggregate JSON records are checked in beside this report under
  `reports/evaluations/sft-continuation/corrected-composition-replay/`.
- The run archive SHA-256 is
  `0e31aba793dcf072b701c746dabcc3e7bfbb9c86bee741bbde1f5a2605d3a360`.
  The original 440 MiB archive, all three full step-25 training checkpoints
  (including optimizer and RNG), parent adapters, metrics and recovery smoke
  remain under `outputs/sft-validation-continuation/20261201-cloud-backup/`.
- Corrected aggregate reports and the merged seed-17 and seed-43 full model
  exports are also stored in that ignored local backup directory. Full model
  weights stay outside Git; this report and code fix are committed to `main`.

## Run details

The run started 2026-12-01 14:10 UTC and completed 14:43 UTC. The validation
prompts contained only allowlisted prompt fields and were scored by the separate
CPU gVisor evaluator. The test split was not sent to training or used for model
selection. A recovery smoke reloaded seed 17's full step-25 checkpoint, restored
392 optimizer parameter states, and completed step 26 without evaluating or
changing the selected checkpoint. Estimated node spend for the three-seed
launch was ¥3.7235 at the configured ¥6.7956/hour rate; this is not a provider
billing statement.
