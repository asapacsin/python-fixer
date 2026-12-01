# SFT continuation server preparation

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

The persistent checkout is clean at `f723780`. The staged base model and all
three parent adapter hashes remain present. Rechecked train, validation and test
split files match the frozen normalized hashes, and the three parent adapter
weights match their manifest hashes. Existing 32-row parent evaluation reports
are present.

Those old per-seed reports do not yet provide valid continuation baselines for
all three seeds. They record 10/32, 7/32 and 4/32 for seeds 17, 29 and 43. The
seed 17 file binds its adapter hash; the seed 29 and 43 files have no metadata
block, so they do not bind scores to the frozen parent hashes. The separate
aggregate extended-policy summary reports
18/32, 17/32 and 17/32, respectively, and does not replace each required
per-problem parent report. The continuation must therefore rescore all three
starting adapters under the frozen 60-second/30-CPU-second policy on the
separate evaluator before any update.

Python 3.12.3 still has no training packages. An isolated venv was created on
`/.platform/state`, and pip was bootstrapped there because the system Python
does not include `ensurepip`. The hash-locked install reached a 594 MB CUDA
dependency download at under 1 MB/s and was stopped before installing the
training stack; no training or optimizer update was run. The node's system CUDA
12.4 libraries are present, but that alone does not prove the locked PyTorch
stack works with this card.

The separate CPU evaluator is still absent: no `runsc`, Docker/Podman runtime,
evaluator process, endpoint, or worker credentials were found. The active SFT
protocol requires this separate gVisor worker for every validation score, so the
three-seed continuation cannot start until that route is available. The actual
provider billing rate for this switched node was not accessible from SSH; the
historical rate shown in the earlier screenshot is not treated as a verified
current rate. Therefore the spend ceiling and full-run budget are not frozen.
