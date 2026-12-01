# SFT continuation server preparation

Checked: 2026-12-01 (Asia/Shanghai). No training was run.

## Server and durable storage

- SSH to `root@221.5.60.34` succeeded using the PC-side key. The key contents
  were not copied or printed.
- The active node reports an inference accelerator with 32,607 MiB VRAM,
  Python 3.12.3, and no `torch`, `transformers`, `peft`, or `trl`
  installation.
- `runsc`, Docker, and an evaluator listener or mounted evaluator credentials
  were not present.
- `/.platform/state` is a writable RBD filesystem with about 187 GiB free.
  `/smoothcloud` is a separate Ceph filesystem, but it is read-only for this
  account. Use `/.platform/state/python-fixer-sft-checkpoints` for run
  checkpoints.
- A disposable file was copied from the PC to `/.platform/state` and back over
  SCP. The SHA-256 hashes matched. The probe files were removed.
- A dedicated PC download destination can be
  `D:/桌面/python-fixer/outputs/sft-validation-continuation/`; download the
  finished run from the persistent path with SCP and verify its checkpoint
  manifests before deleting or releasing the volume.

## Code and artifact state

- The persistent checkout at
  `/.platform/state/python-fixer` is clean at commit
  `1bfeb932198a5450ee3b1d7a8f39ba2b673407db`.
- The continuation scripts pass remote `compileall`.
- The three checked-in SFT adapter hashes match the frozen seed manifest:
  seed 17 `a9e7892e…`, seed 29 `1a0f1ed0…`, seed 43 `a2f43667…`.
- The split audit report was copied to persistent storage and its SHA-256 matched
  the PC copy.
- The exact Qwen3-0.6B base revision is not in the server's shared model store.
  A request to Hugging Face timed out (`HTTP 000`), so the pinned base weights
  could not be staged here.

## Remaining nontraining setup

The active node is still the inference type. It lacks the training packages and
the separate CPU/gVisor evaluator service. The separate evaluator route also
needs an authenticated endpoint and credentials on the eventual training node.
The runner will reject launch without the training GPU preflight, pinned base
model, evaluator report, and persistent checkpoint volume. The full SFT remains
not started.
