# Seed 17 GRPO setup

The default command is in the [launch guide](../docs/grpo-command.md). The selected parent is the merged seed 17 SFT model at step 25. Its reference score is 19/32 with greedy decoding.

`scripts/train_grpo.py` is a single process. Rewards and validation scoring use the repository's Docker sandbox interface directly. The Docker CLI reaches the separate CPU guest through a named SSH Docker context, and candidates run only inside `runsc` there. There is no reward service, port forward, mTLS endpoint or guest helper program (decision 2026-12-02, superseding the remote reward worker for this run).

Train candidates are scored only against the train registry, re-verified under the current sandbox policy (`verification/evidence/m1-v9-train-reverified/`). Validation runs in the training process after each 30-update checkpoint. Greedy decoding of the live LoRA policy follows the parent's protocol (one prompt at a time, 512 new tokens, `enable_thinking=False`). The 32 frozen validation suites are scored with 60 s wall and 30 s CPU limits. The trainer-side controller reads validation fixtures for checkpoint comparison. Only prompt fields reach the generator. This mode does not claim evaluator-side secrecy of the exploratory validation fixtures. Sealed test data are outside this run.

The stop rule, health stops and resume behaviour are implemented in `src/python_fixer/training/grpo_run.py` and tested on CPU with the real TRL Trainer (`tests/test_grpo_run.py`). The whole script has run end to end on CPU (`configs/grpo-cpu-smoke.json`). A run on a live GPU node with the remote CPU guest context is still unverified.
