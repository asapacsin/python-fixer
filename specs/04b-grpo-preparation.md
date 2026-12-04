GRPO PREPARATION — COMPLETE (CPU side); GPU NODE CHECK PENDING
Updated 2026-12-04. No real GRPO training has started. Zero optimizer updates.

Requirements (unchanged)
- Use the selected merged seed-17 SFT step-25 weights as the frozen parent;
  optimize a fresh LoRA with TRL 0.23.1 Dr. GRPO.
- Stochastic training: four candidates per prompt, temperature 0.7,
  top_p 0.8, top_k 20; learning rate 5e-6 and 10 warmup steps.
- Record every optimizer step and reward metrics.
- Save resumable checkpoints every 30 optimizer steps and validate on the
  same 32 frozen problems. Stop at the first tie or decline versus the best;
  retain the earliest best checkpoint, or the SFT parent.
- Greedy decoding is for validation only. Training settings live in one script.
- No Docker, remote reward server, IP/port connection or tunnel during training.
- Preparation must not launch real training or provision a paid node.

Files
Training entry point: scripts/train_grpo.py (embedded config == configs/grpo-seed17-continuation.json)
Local rewards: scripts/grpo_wasi_scoring.py
Preparation: scripts/prepare_grpo_wasi.py
Runtime: src/python_fixer/sandbox/wasi.py and child_wasi.py
Runtime assets: configs/wasi-runtime.lock.json
Design decision: docs/adr/006-docker-free-wasi-rewards.md
Prepared inputs (committed): verification/evidence/grpo-wasi-v2/ (SHA256SUMS)

Root cause of the failed final train verification (fixed)
The WASI sandbox compiled the CPython interpreter lazily, once per thread. The
gateway starts a candidate's 5 s wall clock before calling the sandbox, so the
first suite on each new thread paid the compile (about 2 s alone, about 8 s with
4 threads) and scored TIMEOUT. The first four rows (one per worker) failed this
way; every other row ran in 0.17 s median, at most 203 ms CPU. In training it
would have been worse: GRPO opens a new 4-thread pool per reward call, so the
first candidate on every thread in every step would have received -1 regardless
of its code. Fix: available() compiles once; each thread deserializes (about
0.05 s). Regression test: tests/test_wasi_sandbox.py, cold parallel threads.
gateway.py and docker.py are unchanged, so the historical runsc policy hash
(ef57d864...) that the SFT scores depend on is preserved.

Evidence (this container, CPU only)
- WASI runtime installed from configs/wasi-runtime.lock.json, all hashes verified.
- Isolation preflight PASS 8/8 (host files, GPU, env, stdlib read-only, network,
  timeout, memory, output).
- All 391 train rows verified under the final runtime, three reference/buggy
  repeats each. Train policy d98c7c20...; registry train.jsonl 76f1feb3....
- Seed-17 SFT parent re-measured under the final WASI validation policy
  (f031805c..., 60 s / 30 s): 19/32, evaluation_run_id
  b91f1110-67e0-445c-b015-23e7202484d8. Greedy BF16 inference on CPU (recorded
  in parent.json); matches the earlier GPU/runsc 19/32.
- Pins filled in the embedded config and the JSON copy; both load identically.
- train_grpo.py --check PASS with a local CPU override config (same pins):
  model/registry/validation/parent hashes, WASI controls (reference 1.0, buggy
  0.0), real LoRA trainer built (392 tensors, 10.09M params), 391/391 prompts
  fit, stochastic sampling active, zero optimizer updates. launch-check.json.
- Full suite under the hash-locked training stack (Python 3.12) with the staged
  runtime: 195 tests, 0 failures, 0 skipped. Includes the exact 30-step stop on
  tie, improve-then-plateau selection, and resume of an unchecked checkpoint.
  Default gate (system Python, no stack): 195 run, OK, 33 skipped.
- Four historical logs listed in SHA256SUMS were never committed (*.log is
  ignored); recorded in verification/known-absent-artifacts.json. They remain
  unverifiable; any that reappear are hash-checked.

Remaining before launch (needs the GPU node; not authorized here)
1. On the node, pull this branch and stage the WASI runtime at
   /.platform/state/python-fixer-wasi-runtime (scripts/install_wasi_runtime.py).
   The merged model must already be at the configured model_dir (hash enforced).
2. Run `python scripts/train_grpo.py --check` there (BF16 CUDA). It must pass
   with the committed pins; it is the only GPU-side readiness evidence.
3. Launch risk to confirm before spending: the earlier pilot measured 0/4 groups
   with mixed rewards at temperature 0.7 / top_p 0.8 / top_k 20 (on the earlier
   seed-17 adapter, 128-token cap). If the merged parent behaves the same, the
   zero-std health stop (90%) will pause the run. The required settings are kept
   as specified; changing them is an owner decision.
4. ADR-006 replaces gVisor with WASI; AGENTS.md rule 11 still names gVisor as
   the approved boundary. The owner should record the exception (as ADR-002 did
   for M1) or update the rule.

Status: PREPARATION COMPLETE on CPU. GPU-node --check and launch await the user.
Independent review of this preparation: NOT_VERIFIED.
