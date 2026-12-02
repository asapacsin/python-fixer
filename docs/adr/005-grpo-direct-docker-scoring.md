# ADR-005: GRPO scores candidates through an SSH Docker context, not an mTLS reward service

- Status: Accepted (2026-12-02), decided by the project owner. Applies to the seed-17 GRPO run and later
  GRPO runs unless superseded.
- Supersedes for GRPO: the operator-mTLS reward gateway (`python -m python_fixer.sandbox.server` +
  `RewardClient`) and the multipass guest helper in spec 01 "Trust and failure boundaries" and ADR-002.

## Context

The GRPO runner on `main` (2026-12-02) could not start. It imported a missing `scripts/grpo_guest.py`. Its
fallback needed a reward server and an evaluator process reached through forwarded ports. Earlier pilots lost
training progress when the reward worker's HTTP connection dropped (one-hour pilot report, 2026-11-27). The owner
asked for a single runner with no "connection from another port" path.

## Decision

1. `scripts/train_grpo.py` is one process. The reward callback calls the repository Gateway and `DockerSandbox`
   in-process. The Docker CLI reaches the CPU guest through a **named Docker context with an `ssh://` endpoint**
   (`sandbox.docker_context`). No reward service, listening port, port forward, mTLS endpoint or guest helper exists.
2. Every candidate still runs only in a fresh `runsc` container on the CPU guest, with the policy in
   `configs/sandbox.json` (no network, read-only root, non-root, cgroup limits, pinned image digest).
3. The runner refuses a non-`ssh://` endpoint. That would mean candidates run on the GPU node, which AGENTS rule 11 forbids.
   The only exception is a config that sets `allow_local`, used for CPU smoke runs on a machine with no GPU, model
   credentials or held-out data.
4. Validation checks run in the same process (spec 04). Validation fixtures are on the trainer side, so this
   run does not claim evaluator-side secrecy of validation (spec 04a). The sealed test split is not on the
   trainer and is never read.

## Consequences

- **Departure from spec 01:** the trainer *does* hold Docker authority on the CPU guest (the SSH key of a
  `docker`-group user there). A compromised trainer could start arbitrary containers on the guest. Accepted because
  the guest is disposable and dedicated, and it holds no credentials, checkpoints, model storage or held-out tests.
  Mitigations: a guest-only key, no agent forwarding, the guest firewalled to SSH from the trainer only, and the guest
  destroyed after the study.
- Train-only access is now enforced in-process. The Gateway is built from the train registry only
  (`suite_role="train_reward"`), and it refuses rows whose verification policy hash differs from the running sandbox.
  This replaces the per-certificate allowlist.
- Transport failures surface as Docker CLI errors (`SandboxUnavailable` or `INTERNAL_ERROR` after bounded retries).
  They stop training. They never become rewards (spec 05), and the run resumes from the last sealed checkpoint.
- The mTLS server and `RewardClient` stay in the package for M1 evidence and the independent held-out evaluator.
  They are no longer on the GRPO path.

## Reversal triggers

Use a separately authenticated reward service again if several trainers must share one guest, if the guest must
hold anything sensitive, or if a reviewer requires the trainer to have no container authority.
