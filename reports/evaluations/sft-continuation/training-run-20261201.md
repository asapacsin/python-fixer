# SFT continuation run — 2026-12-01

## Outcome

The three-seed SFT adapter continuation completed on the NVIDIA H200. Each
seed ran 25 optimizer steps, was scored once on the frozen 32-problem validation
set, and stopped because its score was below the unchanged parent adapter.
None of the continuation checkpoints improved validation pass@1. Keep the
original SFT adapters as the selected models; retain the continuation
checkpoints only as negative experimental evidence.

| Seed | Parent adapter | Parent score | Step-25 score | Change | Evaluator failures |
| --- | --- | ---: | ---: | ---: | --- |
| 17 | `qwen3-0.6b-sft-e1-seed17` | 18/32 (56.25%) | 3/32 (9.38%) | −15 problems | 17 `INVALID_OUTPUT`, 15 `OK` |
| 29 | `qwen3-0.6b-sft-e1-seed29` | 17/32 (53.13%) | 2/32 (6.25%) | −15 problems | 15 `INVALID_OUTPUT`, 17 `OK` |
| 43 | `qwen3-0.6b-sft-e1-seed43` | 17/32 (53.13%) | 3/32 (9.38%) | −14 problems | 16 `INVALID_OUTPUT`, 16 `OK` |
| **Mean** | — | **52/96 (54.17%)** | **8/96 (8.33%)** | **−44/96 (−45.83 pp)** | — |

These are paired comparisons within each training seed. All six scores use the
same 32 validation problems, greedy decoding, prompt template, and gVisor
evaluator policy (60-second wall limit, 30-second CPU limit). The aggregate
reports record one improved and 16 regressed problems for seed 17; zero
improved and 15 regressed for seed 29; and one improved and 15 regressed for
seed 43. Parent scores ranged from 53.13% to 56.25%; step-25 scores ranged from
6.25% to 9.38%.

## Run details

- Run: `sft-continuation-20261201`, started 2026-12-01 14:10 UTC and completed
  14:43 UTC.
- Hardware: NVIDIA H200, 143,771 MiB, UUID
  `GPU-df1192e5-d6a2-fa39-f2b6-45f5e94ba662`.
- Base: Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- Each run loaded that seed's existing SFT adapter with a fresh optimizer,
  trained on the frozen 391-row train split, and evaluated only on the
  32-row validation split. The test split was not sent to training or used for
  checkpoint selection.
- Validation prompts were exported with the allowlisted prompt fields; the
  separate CPU gVisor evaluator returned aggregate-only reports.
- Each step-25 adapter, optimizer, RNG state, training metrics, validation
  report, parent adapter and provenance records were mirrored to the server's
  persistent volume. A 440 MiB archive was copied to the PC and verified
  against the server SHA-256:
  `0e31aba793dcf072b701c746dabcc3e7bfbb9c86bee741bbde1f5a2605d3a360`.
  Extraction checks verified all 45 files listed by the checkpoint manifests
  and all three parent adapter hashes. A separate isolated recovery smoke used
  the seed-17 checkpoint re-uploaded from that PC backup: a fresh H200 process
  restored step 25, loaded 392 optimizer parameter states, and completed step 26.
  It did not run validation or change the selected checkpoint. The local smoke
  report and log are alongside the archive.
- Estimated node spend was ¥3.7235 using the configured ¥6.7956/hour rate;
  this is a runtime estimate for the three-seed launch, not the separate
  recovery smoke or the provider's final billing statement.

## Artifacts

The full archive and extracted run records are in the ignored local directory
`outputs/sft-validation-continuation/20261201-cloud-backup/`. It includes each
seed's parent adapter, final step-25 checkpoint (including optimizer and RNG
state), run manifest, training metrics, validation candidates and aggregate
reports, plus the cloud launch record. The original, already tracked adapters
under `models/` remain the recommended weights because they scored higher.
Their local SHA-256 values match the parent adapters in the backup, and the
adapter files are present on GitHub `main`.

Per-seed aggregate reports:

- Seed 17: parent `18/32`; step 25 `3/32`.
- Seed 29: parent `17/32`; step 25 `2/32`.
- Seed 43: parent `17/32`; step 25 `3/32`.

The generated continuation weights are not promoted or substituted for the
original adapters.
