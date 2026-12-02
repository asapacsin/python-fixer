# Qwen3-0.6B SFT continuation — seed 17 (selected)

Standalone merged model selected from the 2026-12-01 SFT continuation run.

- Base: Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- Lineage: seed 17 E1 SFT parent adapter, then the seed 17 continuation adapter
  at optimizer step 25, merged into the base in that order.
- Validation: 19/32 (59.38%) versus its same-policy parent at 18/32 (56.25%);
  +1 solved problem, with 1 improved and 0 regressed cases.
- Policy: greedy decoding on the frozen 32-problem validation split; 60-second
  wall-clock and 30-second CPU limits. This is exploratory validation evidence.
- SHA-256 (`model.safetensors`):
  `f55081e7b2860d769ff4e05c641040122b31b3655baa1d9533595f08f3c2c070`.

The corrected aggregate report and full provenance are in
[`training-run-20261201.md`](../../reports/evaluations/sft-continuation/training-run-20261201.md).
