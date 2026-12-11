GRPO PREPARATION — PAUSED
Saved 2026-12-04, Asia/Taipei. No real GRPO training has started.

Requirements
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

Current files
Desktop repository: C:\Users\Administrator\Desktop\python-fixer
Training entry point: scripts/train_grpo.py
Local rewards: scripts/grpo_wasi_scoring.py
Preparation: scripts/prepare_grpo_wasi.py
Runtime: src/python_fixer/sandbox/wasi.py and child_wasi.py
Runtime assets: configs/wasi-runtime.lock.json
Design decision: docs/adr/006-docker-free-wasi-rewards.md
Remote prepared checkout: /.platform/state/python-fixer-grpo-local-prepared

Current evidence
- Preliminary Docker-free WASI runtime verified all 391 training rows and
  measured the existing SFT parent at 19/32. This is not a GRPO result.
- Final native-file-output runtime passed five real local integration tests,
  including resource limits and denied host/network access, with exit code 0.
- Repository specification validator passed locally.
- Final local full suite: 185 tests, 3 failures, 10 errors, 27 skipped.
- Final local train-data verification failed: reference did not pass every test.
  Diagnose the failing row/runtime budget before retrying; do not drop the row
  or reuse preliminary evidence as if final verification passed.
- The final runtime differs from the preliminary runtime: its data proofs and
  baseline scoring must be rebound before declaring readiness.

Remaining work when resumed
1. Inspect the final local data-verification and full-test logs under work/;
   treat interrupted or incomplete outputs as unverified.
2. Resolve remaining tests and independent review findings. Historical artifact
   manifests also reference four absent log files; preserve that limitation.
3. Finish final runtime-bound train verification; bind the parent candidate
   hashes to the same validation policy, then fill PREPARATION_REQUIRED pins
   in the embedded default configuration and its JSON copy.
4. Sync final source and prepared inputs to the remote checkout, preserving its
   existing changes. Run train_grpo.py --check with the actual BF16/LoRA trainer;
   verify stochastic generation and zero optimizer updates.
5. Confirm the exact 30-step stopping test, checkpoint/resume checks and current
   source/evidence hashes before marking preparation complete.

Status: PREPARATION INCOMPLETE. The node was last unreachable. Keep it stopped
until a final sync/GPU check is needed. No further work or spending is authorized
by this saved specification; wait for the user to resume.

Update 2026-12-11 (local Windows CPU work; no model loaded, no training, no node)
- Root cause of the data-verification failure: execute_suite started its wall
  clock before each worker thread compiled the WASI module, so each thread's
  first reference suite reported TIMEOUT with 0 ms CPU. The data was not wrong;
  no row was dropped. The same defect would have given false zero rewards to the
  first candidate scored on each reward thread.
- Fix: WasiSandbox.warm() compiles once outside timed work; each thread keeps
  its own Engine and deserializes the module. make_sandbox() calls warm().
  gateway.py is unchanged so frozen historical protocol hashes still hold.
  Regression test: tests/test_wasi_sandbox.py (concurrent first suites).
- Also fixed UTF-8 reads in src/python_fixer/data/build.py (Windows cp950).
- Fresh 391-row verification under the final code, three repeats: PASS, exit 0.
  Output .ai-native/wasi-v3-20261211/ (train sha256 a511d52d...16fa0,
  WASI train policy sha256 0479c452...b515db), log
  .ai-native/data-verify-v3-20261211.log. train_jsonl_sha256 is now pinned.
  The older .ai-native/wasi-v2 registry is stale (different runtime code).
- Local suite with the staged runtime: 194 tests, 1 failure, 2 errors, 27
  skipped. Remaining: two Linux-only child.py tests (no `resource` on Windows)
  and the four known absent historical logs. Re-run the suite on Linux.

Still required (needs the GPU node and explicit authorization)
- Rescore the seed-17 parent under the new validation policy (the policy hash
  changed with the fix): sync source plus .ai-native/wasi-v3-20261211 to the
  node, run prepare_grpo_wasi.py there, then pin parent.evaluation_run_id.
- Run train_grpo.py --check / prepare_grpo_node.sh (zero optimizer updates),
  the 30-step stopping test and checkpoint/resume checks.
Status remains PREPARATION INCOMPLETE until those pass.

Update 2026-12-11 (node): parent re-scored 19/32, evaluation_run_id pinned, train_grpo.py --check
passed. Current status and remaining gates: see 04c-grpo-training-pipeline.md.
