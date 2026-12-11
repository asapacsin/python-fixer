# Seed-17 GRPO: Docker-free preparation and launch

All default training settings live in `scripts/train_grpo.py`. The JSON config
is an auditable copy. Use the existing environment pinned by
`requirements-train.lock`. No real training runs during preparation.

```sh
cd /.platform/state/python-fixer-grpo-local-prepared
PY=/.platform/state/venvs/python-fixer-sft-20261201/bin/python
$PY scripts/train_grpo.py --show-config  # view settings only
bash scripts/prepare_grpo_node.sh        # full readiness check; zero optimizer updates
$PY scripts/train_grpo.py               # train only when explicitly authorized
$PY scripts/train_grpo.py --resume      # restore sealed Trainer/optimizer/RNG state
```

For a replacement node, stage the same model, prepared data/evidence and runtime
artifacts first. `scripts/install_wasi_runtime.py` installs hash-locked WASI assets
during setup. It downloads no model weights. Network access is not used by the
training or reward path; loading the model and tokenizer is local-only.

## Settings and stopping

- Parent: merged seed-17 SFT step 25, model SHA-256
  `f55081e7b2860d769ff4e05c641040122b31b3655baa1d9533595f08f3c2c070`.
- Train a fresh rank-16 LoRA over frozen SFT weights with TRL 0.23.1 Dr. GRPO,
  AdamW, learning rate 5e-6, ten warmup steps, beta 0, BF16 and gradient checkpointing.
- Sample four candidates per prompt with temperature 1.2, top_p .99, top_k 0 (see spec 04c decision 2026-12-11).
  Each update uses four prompts / 16 completions. These are initial settings,
  not a claim that the hyperparameters are optimal.
- Record every optimizer step, loss/gradient metrics and reward groups. Every
  30 steps, save full resumable Trainer state, seal its hashes and mirror it to
  persistent storage on another filesystem.
- Greedily validate the live policy on the same 32 frozen problems. Greedy
  decoding is only for checkpoint comparison, never the training sampler.
  Continue only at +1 solved over the best; a tie or decline stops and keeps
  the earliest best checkpoint, or the SFT parent when none improved.
- Health stops also halt non-finite loss/gradients, excessive truncation or
  zero-variance rewards. Resume completes interrupted validation before updating.

## Local rewards

Candidate Python runs in a fresh capability-limited CPython WebAssembly instance
using Wasmtime. There is no Docker, daemon, privilege requirement, remote worker,
reward service, tunnel, IP address or port in the training path. Expected values
and comparisons stay outside candidate execution. Only the hash-locked standard
library is exposed read-only; model files, host paths, environment, GPU devices
and network are unavailable. CPU/wall time, memory and output are bounded.

All 391 train rows require three repeated reference/buggy verifications under
the exact runtime identity. Preparation data and proofs are stored in
`.ai-native/wasi-v2/`. The parent model's cached, hash-bound greedy generations
are scored under the same validation runtime as every later GRPO checkpoint.
Historical runsc scores are not silently reused for a different runtime.

Logs: `training-metrics.jsonl`, `reward-ledger.jsonl`, `run-manifest.json`, and
`evaluations/step-N.json`. Local run:
`/tmp/python-fixer-grpo-seed17-wasi-v1`; persistent mirror:
`/.platform/state/python-fixer-grpo/checkpoints/`.

See [ADR-006](adr/006-docker-free-wasi-rewards.md). Historical CPU smoke evidence
covers the earlier runtime only and does not replace current readiness checks.
