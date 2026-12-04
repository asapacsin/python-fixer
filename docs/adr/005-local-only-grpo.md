# ADR-005: local-only GRPO execution

Superseded by [ADR-006](006-docker-free-wasi-rewards.md); retained as decision history.

Decision: 2026-12-04, requested by the user. This supersedes ADR-001's separate
CPU-worker placement for this exploratory GRPO run and the SSH Docker-context
transport in the earlier setup. Keep the established gVisor containment boundary.

The user requires a script containing the training settings and no other IP/port
connections during training. The default runner therefore uses only a local
Unix Docker socket. SSH/TCP contexts, reward services, port forwards and remote
evaluation subprocesses are refused. Model/tokenizer loading is local-only,
Hugging Face integrations are offline and external reporting is disabled.

Candidate code runs only in enforcing runsc containers with no network, devices,
host mounts, credentials or training artifacts. It never runs directly in the
trainer process or host Python. Full live isolation probes and known reference /
buggy reward controls must pass before training. Do not weaken cgroups or fall
back to host execution to accommodate a restricted provider container.

All default settings live in `scripts/train_grpo.py`. The JSON config is an
auditable copy, tested for equality. Train stochastic groups of four candidates
(temperature .7, top_p .8, top_k 20) using TRL 0.23.1 Dr. GRPO and a fresh LoRA on
the pinned merged seed-17 SFT step-25 policy. These are initial values, not proven
optimal hyperparameters. Greedy decoding is reserved for the frozen validation
comparison with the 19/32 parent.

Log every optimizer step. Save, seal and mirror full Trainer state every 30
updates. Continue only after at least one additional solved validation problem;
stop on a tie or decline and select the earliest best checkpoint (or parent).

The inference node has the pinned model and locked Python environment. On
2026-12-04 it lacks Docker/runsc, has read-only cgroups and no CAP_SYS_ADMIN.
Local runtime readiness remains blocked until the provider exposes an enforcing
local sandbox. Preparing the script does not authorize training or provisioning.
