# Seed-17 Docker-free GRPO setup

Use the [launch guide](../docs/grpo-command.md). All default settings are embedded
in `scripts/train_grpo.py`; the selected parent is merged seed-17 SFT step 25.

Per [ADR-006](../docs/adr/006-docker-free-wasi-rewards.md), trusted rewards and
validation execute candidate Python in local capability-limited WebAssembly.
No Docker, remote endpoint, IP address, port, tunnel or privileged operation is
required. Runtime and stdlib hashes, actual capability probes, reference/buggy
controls, verified train data and the frozen model are checked before launch.

Sample four candidates with temperature .7, top_p .8, top_k 20 and optimize a
fresh LoRA using Dr. GRPO. Log every optimizer step. Every 30 updates save/seal/
mirror full Trainer state and validate greedily on the frozen 32 problems.
Continue only at +1 solved over the best. Stop on the first tie or decline and
keep the earliest best checkpoint or the SFT parent. Readiness constructs the
actual BF16 trainer but performs zero optimizer updates.

The runtime change requires new three-repeat verification of all 391 training
rows and a parent score under the same runtime as subsequent checkpoints.
Preparation evidence is stored separately from historical runsc evidence.
