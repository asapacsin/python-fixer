# Qwen3-0.6B SFT continuation — seed 43 (selected)

Standalone merged model selected from the 2026-12-01 SFT continuation run.

- Base: Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- Lineage: seed 43 E1 SFT parent adapter, then the seed 43 continuation adapter
  at optimizer step 25, merged into the base in that order.
- Validation: 19/32 (59.38%) versus its same-policy parent at 17/32 (53.13%);
  +2 solved problems, with 2 improved and 0 regressed cases.
- Policy: greedy decoding on the frozen 32-problem validation split; 60-second
  wall-clock and 30-second CPU limits. This is exploratory validation evidence.
- SHA-256 (`model.safetensors`):
  `f1607e789244553bff6152b923e0325fa55b82049367aa4b9c337892ec177b15`.

The corrected aggregate report and full provenance are in
[`training-run-20261201.md`](../../reports/evaluations/sft-continuation/training-run-20261201.md).
