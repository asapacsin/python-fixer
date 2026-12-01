# SFT continuation server preparation

This document is a preparation snapshot; its pre-launch blocker list is
superseded by the completed run and results in
`training-run-20261201.md`.

Initial check: 2026-12-01 (Asia/Shanghai). No training was run at that check.

## Server and durable storage

- SSH to `root@221.5.60.34` succeeded using the PC-side key. The key contents
  were not copied or printed.
- The node initially reported an inference accelerator with 32,607 MiB VRAM,
  Python 3.12.3, and no `torch`, `transformers`, `peft`, or `trl`
  installation.
- `runsc`, Docker, and an evaluator listener or mounted evaluator credentials
  were not present.
- `/.platform/state` is a writable RBD filesystem with about 187 GiB free.
  `/smoothcloud` is a separate Ceph filesystem, but it is read-only for this
  account. Put the live training run under node-local scratch (for example
  `/tmp/python-fixer-sft-runs`) and set `--mirror-dir` to
  `/.platform/state/python-fixer-sft-checkpoints`; the runner requires these
  paths to be on different filesystems. The RBD mirror survives node replacement.
- A disposable file was copied from the PC to `/.platform/state` and back over
  SCP. The SHA-256 hashes matched. The probe files were removed.
- A dedicated PC download destination can be
  `D:/桌面/python-fixer/outputs/sft-validation-continuation/`; download the
  finished run from the persistent path with SCP and verify its checkpoint
  manifests before deleting or releasing the volume.

## Code and artifact state

- The persistent checkout at
  `/.platform/state/python-fixer` was clean at commit
  `a6517ffc9143aa705596b707cc5399167f3d549d` when first checked, then fast-
  forwarded through the staging/report commits. The final server check for this
  preparation update found it clean at `72ba394`, matching GitHub `main`.
- The continuation scripts pass remote `compileall`.
- The runner and GPU preflight now share a live device identity check for the
  current CUDA name, ordinal, UUID, and total VRAM. Eight focused continuation
  tests pass locally; this code guard does not replace the required live
  training-GPU preflight.
- The three checked-in SFT adapter hashes match the frozen seed manifest:
  seed 17 `a9e7892e…`, seed 29 `1a0f1ed0…`, seed 43 `a2f43667…`.
- The split audit report was copied to persistent storage and its SHA-256 matched
  the PC copy.
- The exact Qwen3-0.6B base revision
  `c1899de289a04d12100db370d81485cdf75e47ca` is staged on persistent storage at
  `/.platform/state/models/qwen3-0.6b-c1899de`, downloaded from `hf-mirror.com`.
  SHA-256 checks passed for all seven runtime files, including the 1.5 GB model
  weights. The resulting manifest is
  [qwen3-0.6b-c1899de-SHA256SUMS](qwen3-0.6b-c1899de-SHA256SUMS), and the
  server-side `sha256sum --check` passed against it. The directory includes the
  pinned revision marker and source record. Hugging Face's direct endpoint had
  timed out (`HTTP 000`); using the mirror completed staging.

## Remaining nontraining setup

At the initial check the node was still the inference type. It lacked PyTorch,
Transformers, PEFT, TRL, Accelerate, Datasets, and the separate CPU/gVisor
evaluator service.
The separate evaluator route also needs an authenticated endpoint and
credentials on the eventual training node. The runner will reject launch
without the training GPU preflight, evaluator report, and persistent checkpoint
volume. The full SFT remains not started.

## Recheck after the node switch

Checked again on 2026-12-01 at 16:05 Asia/Shanghai. The node is now advertising
`高性能训练卡`, with 143,771 MiB VRAM, GPU UUID
`GPU-df1192e5-d6a2-fa39-f2b6-45f5e94ba662`, driver 590.44.01 and CUDA 13.1
driver support. This is evidence of the provider's training-card label only;
PyTorch backward/optimizer support and the required SFT preflight are still
unverified.

The persistent checkout is clean at `f29b272`. The staged base model and all
three parent adapter hashes remain present. Rechecked train, validation and test
split files match the frozen normalized hashes, and the three parent adapter
weights match their manifest hashes. Existing 32-row parent evaluation reports
are present.

The earlier per-seed files report 10/32, 7/32 and 4/32 under a different,
stricter policy hash (`5bea6490…`). The extended report uses the continuation's
60-second/30-CPU-second policy hash (`ef57d864…`), which matches the current
policy implementation. It contains 32 ordered per-problem outcomes and
candidate hashes for each seed; the counts 18/32, 17/32 and 17/32 match the
aggregate summary. The summary's run IDs and adapter hashes match the three
saved adapters and their run manifests.

`scripts/derive_sft_parent_reports.py` verifies those source artifacts and emits
one parent score report per seed without rescoring. It records source SHA-256s
and explicitly marks that no new scoring occurred. Its two focused tests pass.

The system Python 3.12.3 still has no training packages. An isolated venv was
created on `/.platform/state`, and pip was bootstrapped there because the system
Python does not include `ensurepip`. The node also has a preinstalled Conda
environment at `/opt/conda/envs/pytorch` with PyTorch 2.11.0+cu128,
Transformers 5.7.0, PEFT 0.18.1, TRL 0.24.0, Accelerate 1.11.0 and Datasets
4.0.0. Torch reports CUDA available and sees the H200, but these versions differ
from the project's hash lock (PyTorch 2.8.0, Transformers 4.56.2, PEFT 0.17.1,
TRL 0.23.1, Accelerate 1.10.1 and Datasets 4.1.1), so this environment has not
passed the current continuation preflight.

A hash-locked install from `requirements-train.lock` has now completed in the
persistent venv. `pip check` passes, all locked package versions match, and the
8 continuation-state tests pass there. `compileall` passes for `scripts/` and
`src/`; the split audit passes and writes its aggregate report to persistent
storage. A CUDA tensor kernel returned 2.0. The live identity helper reports
NVIDIA H200, device 0, the same UUID above, and 150,111,715,328 bytes of VRAM,
matching the existing PASS SFT preflight report. That report records 20
nonzero-gradient smoke updates and optimizer/checkpoint resume checks using the
same locked PyTorch 2.8.0+cu128 stack. No continuation update was run.

The separate CPU evaluator is not currently reachable. A historical PASS report
records a three-problem mTLS probe to `127.0.0.1` and identifies it as the
separate gVisor worker, but the current node has no listener on the recorded
port 18443, no active tunnel/process, and no worker endpoint or credentials in
the current configuration. The active SFT protocol requires this separate
worker for every validation score, so the three-seed continuation cannot start
until that route is re-established. The actual provider billing rate for this
switched node was not accessible from SSH; the historical rate shown in the
earlier screenshot is not treated as a verified current rate. Therefore the
spend ceiling and full-run budget are not frozen.
