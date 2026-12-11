# Seed-17 GRPO training pipeline setup

Recorded 2026-12-11. This spec describes the GRPO training pipeline as it is set
up in this repository, and which readiness gates have passed. It supersedes the
"current files" list in [04b](04b-grpo-preparation-paused.md); the requirements
in [04](04-grpo-training.md) and [04a](04a-grpo-setup.md) still apply.

**Status: SETUP COMPLETE (2026-12-11).** Every readiness gate below passed on the GPU node except the independent review, which has no configured reviewer, and the four historical logs the M1 artifacts reference but never committed (a recorded limitation). No real GRPO training has run; launching it still needs explicit authorization. No real GRPO
training has run. Do not launch training until every gate in "Readiness gates"
below is PASS.

## One script, no ports

Training is one script, `scripts/train_grpo.py`, running as one process on the
node. Rewards and validation run in-process in local WebAssembly. Nothing in the
training or reward path opens a socket, port, HTTP/SSH connection, tunnel, reward
server, Docker container or extra process. `--check` reports the sandbox as
`local-wasi:no-network`. The config loader rejects any remote endpoint or Docker
setting. The only `socket` call is an isolation probe that must fail inside the
sandbox. SSH is used only by the optional operator helper `run_grpo_on_node.ps1`
to start `--check`; it is not part of training.

## Pipeline overview

```
frozen train source (391 rows, m1-v9)
   │  prepare_grpo_wasi.py --data-only    3× reference/buggy verification in WASI
   ▼
.ai-native/wasi-v3-20261211/train.jsonl   (hash-pinned in train_grpo.py)
   │
   │  merged seed-17 SFT step-25 parent (frozen) + fresh rank-16 LoRA
   ▼
train_grpo.py  ── TRL 0.23.1 Dr. GRPO ──►  4 candidates / prompt
   │                                         │
   │                      grpo_wasi_scoring.py: local WASI sandbox → reward 0/1
   │◄────────────────────────────────────────┘
   ▼
every 30 optimizer steps: seal + mirror checkpoint, greedy validation on 32
frozen problems, continue only at +1 solved over best
```

## Components

| Part | File | Role |
| --- | --- | --- |
| Entry point and all default settings | `scripts/train_grpo.py` | Builds the trainer, runs `--check`, `--show-config`, training and `--resume`. The embedded `DEFAULT_CONFIG` is authoritative. |
| Auditable config copy | `configs/grpo-seed17-continuation.json` | Must equal `DEFAULT_CONFIG` exactly. |
| Data and parent preparation | `scripts/prepare_grpo_wasi.py` | Verifies train rows, scores the parent on validation. Zero optimizer updates. |
| Reward and validation scoring | `scripts/grpo_wasi_scoring.py` | `make_sandbox()` (warms the runtime), isolation preflight, candidate scoring. |
| Sandbox runtime | `src/python_fixer/sandbox/wasi.py`, `child_wasi.py` | Runs candidate Python in a fresh Wasmtime instance per suite. |
| Trusted comparison | `src/python_fixer/sandbox/gateway.py` | Owns tests and expected values; candidates never see them. Unchanged so frozen historical protocol hashes still hold. |
| Runtime install | `scripts/install_wasi_runtime.py`, `configs/wasi-runtime.lock.json` | Hash-locked wasmtime 51.0.0 wheel and CPython 3.12.0 WASI build. Setup only, never at training time. |
| Node readiness | `scripts/prepare_grpo_node.sh`, `scripts/run_grpo_on_node.ps1` | Runs `train_grpo.py --check` on the node over SSH. Never launches training. |
| Launch guide | [docs/grpo-command.md](../docs/grpo-command.md) | Commands and operator notes. |
| Design decision | [ADR-006](../docs/adr/006-docker-free-wasi-rewards.md) | Docker-free local WASI rewards. |

## Inputs

- **Parent model:** merged seed-17 SFT step 25 at
  `/.platform/state/python-fixer-sft-checkpoints/seed-17/selected-merged-step25`,
  `model.safetensors` SHA-256
  `f55081e7b2860d769ff4e05c641040122b31b3655baa1d9533595f08f3c2c070`. Loaded
  local-only; no weights are downloaded.
- **Train source:** `verification/evidence/m1-v9/m1-fixtures-v9/train.jsonl`,
  SHA-256 `3cc3007c724d89692b24573af28f3882aba9407edabc4d07734ad8dfbcc67928`,
  391 rows.
- **Prepared train registry:** `.ai-native/wasi-v3-20261211/train.jsonl`, SHA-256
  `a511d52d5c5c006591f1df17ffda004fd84e9a0a28763117be815fd513a16fa0`, with 391
  per-row evidence files and `registry-manifest.json`.
- **Validation:** `verification/evidence/m1-v9/m1-fixtures-v9/validation.jsonl`
  and `configs/grpo-validation-prompts.jsonl` (32 frozen problems). Never used
  for training, rewards or prompts.
- **Software:** pinned by `requirements-train.lock` (torch 2.8.0, transformers
  4.56.2, peft 0.17.1, trl 0.23.1, accelerate 1.10.1, datasets 4.1.1).

## Rewards and sandbox

- Each candidate suite runs in a fresh capability-limited CPython WebAssembly
  instance. Only the hash-locked stdlib is preopened read-only. No host files,
  environment, GPU devices, network, Docker, remote service, tunnel or port.
- Training limits: 5 s wall, 2 s CPU. Validation limits: 60 s wall, 30 s CPU.
  On Windows (no per-thread CPU clock) the wall bound is tightened to the CPU
  bound.
- Reward is binary: 1 only when every test returns the exact expected value,
  compared on the trusted side.
- The policy SHA-256 covers the runtime lock, limits and the source of
  `wasi.py`, `child_wasi.py` and `gateway.py`. Any change to those files gives a
  new policy identity and requires re-verifying train data and re-scoring the
  parent.
- Current train policy SHA-256:
  `0479c452fa84f02b1f25be570347989443e08eee6bd2e6ef87a2a33924b515db`.

### Fix recorded 2026-12-11

`execute_suite` starts its wall clock before calling the sandbox. Previously each
worker thread compiled the WASI module inside that window, so the first suite on
every thread returned TIMEOUT with 0 ms CPU. This caused the earlier "reference
did not pass every test" failure and would have given false zero rewards to the
first candidate on each reward thread. `WasiSandbox.warm()` now compiles once
outside timed work; each thread keeps its own Engine (epoch interrupts are per
engine) and deserializes the precompiled module. `make_sandbox()` calls `warm()`.
Regression test: `tests/test_wasi_sandbox.py`.

## Training settings

- Fresh LoRA: r 16, alpha 32, dropout 0.05, all attention and MLP projections.
- TRL Dr. GRPO (`loss_type dr_grpo`), beta 0, epsilon 0.2, group reward scaling,
  truncated completions masked, BF16, gradient checkpointing, no vLLM.
- Sampling: 4 candidates per prompt, temperature 1.2, top_p 0.99, top_k 0 (changed 2026-12-11, see the decision below).
  Greedy decoding is used only for validation.
- Update: 4 prompts / 16 completions per optimizer step (batch 1, gradient
  accumulation 16). Learning rate 5e-6, constant with 10 warmup steps.
- Prompt up to 1536 tokens, completion up to 512 tokens.
- These are initial settings, not a claim that they are optimal.

## Stopping, checkpoints and resume

- Log every optimizer step (`training-metrics.jsonl`) and every reward group
  (`reward-ledger.jsonl`).
- Every 30 optimizer steps: save full Trainer, optimizer and RNG state, seal its
  hashes, mirror it to `/.platform/state/python-fixer-grpo/checkpoints/`, then
  validate greedily on the 32 frozen problems (`evaluations/step-N.json`).
- Continue only when solved count is at least best + 1. The first tie or decline
  stops the run; keep the earliest best checkpoint, or the SFT parent if no
  checkpoint improved on it.
- Health stops: non-finite loss or gradients, truncation above 20 % or more than
  90 % zero-variance reward groups over a 100-group window.
- `--resume` restores sealed state and completes any interrupted validation
  before the next update.
- Local run directory: `/tmp/python-fixer-grpo-seed17-wasi-v1`.

## Commands

```sh
cd /.platform/state/python-fixer-grpo-local-prepared
PY=/.platform/state/venvs/python-fixer-sft-20261201/bin/python
$PY scripts/install_wasi_runtime.py               # setup only
$PY scripts/prepare_grpo_wasi.py                  # data + parent score, zero updates
$PY scripts/train_grpo.py --show-config           # view settings
bash scripts/prepare_grpo_node.sh                 # readiness, zero updates
$PY scripts/train_grpo.py                         # train: explicit authorization only
$PY scripts/train_grpo.py --resume
```

## Readiness gates

| Gate | Status | Evidence |
| --- | --- | --- |
| WASI runtime installed and hash-verified | PASS (local Windows) | `install_wasi_runtime.py` exit 0 |
| WASI integration tests incl. isolation and concurrency regression | PASS (local Windows) | `tests/test_wasi_sandbox.py`, 6 tests |
| 391 train rows, 3× reference/buggy verification under final code | PASS (local Windows) | `.ai-native/data-verify-v3-20261211.log`, exit 0 |
| `train_jsonl_sha256` pinned in script and JSON copy | PASS | values equal; JSON equals `DEFAULT_CONFIG` |
| Repository validator | PASS | `validate_repository.py` |
| Unit suite (Windows) | 194 run, 1 failure, 2 errors, 27 skipped | Failures: two Linux-only `child.py` tests (`resource` module), four known absent historical logs |
| Unit suite on Linux (node) | PASS except known limitation | 194 run. `child.py` Linux tests pass. `test_adapter_save_reload_reproduces_logits` failed only because the Trainer moved the tiny CPU model to the GPU; the test now compares on CPU and all 9 SFT tests pass. Remaining failure: four absent historical logs |
| Parent re-scored under the current validation policy; `parent.evaluation_run_id` pinned | PASS (node) | 19/32 solved, run id `ddf6ff2f-895c-4085-8a2d-d9e8db442136`, validation policy `9852d89f...5ff693`, zero updates. Linux train policy hash equals the Windows one (`0479c452...`). Report copied to `.ai-native/wasi-v3-20261211/parent.json` |
| `train_grpo.py --check` with the real BF16/LoRA trainer, zero updates | PASS (node, 32 GB GPU) | `prepare_grpo_node.sh` exit 0: inputs, sandbox controls via `local-wasi:no-network`, cuda device |
| 30-step stopping test and checkpoint/resume check | PASS (node) | `tests/test_grpo_run.py`, 13/13 OK, incl. `test_exact_30_step_check_stops_on_tie_and_logs_every_step` and `test_resume_evaluates_checkpoint_whose_check_never_ran` |
| Independent review | NOT_VERIFIED | none configured |

## Remaining steps

Done 2026-12-11 on the node (fresh Ubuntu 22.04 machine): pinned environment
installed from `requirements-train.lock` with hashes enforced, parent weights
pulled from Git LFS (SHA-256 matches), WASI runtime installed, source and
registry synced, parent re-scored, all pins filled, `--check` passed.

Launch (explicit authorization required):

```sh
cd /.platform/state/python-fixer-grpo-local-prepared
/.platform/state/venvs/python-fixer-sft-20261201/bin/python scripts/train_grpo.py
```

Starting the node costs money and needs explicit authorization each time.

## First real run (2026-12-11)

Launched `train_grpo.py` on the node with the registered settings. The first
launch never started because the node container restarted; the relaunch ran.

- About 14 s per optimizer step on the 32 GB GPU.
- Stopped at step 25 by the health monitor: `PAUSED_FOR_DIAGNOSIS`,
  "zero-std groups 0.94 > 0.9 over 100 groups". Exit code 1. No validation check
  ran and no checkpoint was saved; the selected model remains the SFT parent
  (19/32).
- Over the 25 steps: mean reward 0.868, mean fraction of zero-variance groups
  0.94, sampling entropy about 0.01.
- Diagnosis: with temperature 0.7, top_p 0.8, top_k 20 the parent produces
  near-identical candidates, and it already solves most training prompts, so
  almost every group has equal rewards and gives no GRPO gradient. This repeats
  the earlier pilot finding in GRPO_STRATEGY.md (0/4 mixed groups at these
  settings, 3/4 with temperature 1.2, top_p 0.99, top_k 0).
- This is a negative result under the registered settings and is kept. Any
  change of sampling or training rows is a scope change that must be recorded
  before a new run.


## Decision 2026-12-11: wider training sampling (run v2-wide)

Why: the v1 run stopped at step 25 with 94 % zero-variance reward groups, so the
registered sampling (temperature 0.7, top_p 0.8, top_k 20) gave GRPO almost no
learning signal. The pilot in GRPO_STRATEGY.md measured 3/4 mixed-reward groups
with wider sampling versus 0/4 at the registered values.

Change (approved by the user): training sampling is now temperature 1.2,
top_p 0.99, top_k 0 (disabled). Everything else is unchanged: same parent, data,
rewards, sandbox, learning rate, 512-token cap, 30-step validation with greedy
decoding, +1-solved plateau rule and health stops. New run id
`python-fixer-grpo-seed17-wasi-v2-wide`, run dir
`/tmp/python-fixer-grpo-seed17-wasi-v2-wide`; the paused v1 run is kept as is.
Tests that pin the sampling values were updated to the new values.

Risk: wider sampling can raise truncation; the existing 20 % truncation health
stop still applies.
