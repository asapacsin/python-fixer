# Seed 17 GRPO setup

Operator checklist for the run specified in [spec 04](04-grpo-training.md#runner-contract-scriptstrain_grpopy).
The command is in the [launch guide](../docs/grpo-command.md). The scoring path is decided in
[ADR-005](../docs/adr/005-grpo-direct-docker-scoring.md).

1. **GPU node:** this checkout, `requirements-train.lock`, a BF16 CUDA GPU, and the merged seed 17 SFT model at
   the `model_dir` in `configs/grpo-seed17-continuation.json` (`model.safetensors` `f55081e7…`). Put `run_dir` and the
   checkpoint mirror on different filesystems.
2. **CPU guest:** a disposable VM with Docker and gVisor `runsc` (cgroups enforced), and the pinned image
   `python@sha256:07d48240…` pulled. It must hold no credentials, model files or held-out data, and accept SSH only from
   the GPU node.
3. **Docker context on the GPU node:** `docker context create python-fixer-cpu --docker host=ssh://USER@GUEST`, using a
   guest-only key with no agent forwarding. Check it with `docker --context python-fixer-cpu info`; `runsc` must be listed.
4. **Train registry:** must be verified under the sandbox code that will run. The `--check` controls fail
   otherwise. To re-verify, run `scripts/reverify_train_subset.py` over all train IDs with
   `configs/sandbox.json`, then pin the new `train_jsonl` hash in the config.
5. `python scripts/train_grpo.py --check`, then `python scripts/train_grpo.py`. After an interruption, use
   `python scripts/train_grpo.py --resume`.

The trainer-side controller reads validation fixtures for checkpoint comparison. Only prompt fields reach the
generator. This run does not claim evaluator-side secrecy of the exploratory validation fixtures.
Sealed test data stay outside this run.
