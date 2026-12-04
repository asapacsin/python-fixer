# ADR-006: Docker-free, local WASI rewards

Decision: 2026-12-04. The user requires a pipeline for the existing node, without
Docker or training-time remote reward connections. This supersedes ADR-005's
Docker/runsc requirement for the seed-17 GRPO preparation.

Candidate Python runs in CPython 3.12.0 compiled for WASI, hosted by Wasmtime
51.0.0. Official runtime assets and the wheel are hash-pinned in
`configs/wasi-runtime.lock.json`. No daemon, privileges, container mounts,
Docker socket, address, port, SSH context or reward server is required.
Model/tokenizer loading and external integrations are offline during training.

Each suite uses a fresh WebAssembly instance with a 256 MiB linear-memory limit.
Only the pinned Python standard library is preopened, read-only. Environment,
stdin, network sockets, host paths, model files, GPU devices and credentials are
not inherited. Native output files remain outside all guest preopens; output is
capped and boundedly read. An epoch monitor interrupts at the suite's wall/CPU
limit. Resource probes bypass the AST filter to check the WASI boundary itself.
The AST allowlist is an additional language policy, not the isolation boundary.

The trusted shim recreates candidate globals per test. It forbids attribute
mutation, preventing direct alteration of shared allowed modules. Only test
inputs enter WebAssembly; expected values and reward comparisons stay in the
trusted gateway. A candidate cannot supply its own test results or PASS flag.

This changes Python/platform execution semantics and policy identity. All 391
training rows must be reverified (three reference/buggy repetitions) under the
exact runtime before use. The selected merged seed-17 SFT model's greedy
candidates must be scored under the same validation runtime as every future
GRPO checkpoint. Historical runsc scores alone are insufficient.

Initial WASI verification measured the SFT parent at 19/32. A subsequent I/O fix
replaces Python callbacks with native output sinks to avoid interpreter shutdown
callbacks. That change requires new runtime-bound verification; earlier evidence
remains separate and must not be relabeled as final evidence.

Training remains TRL Dr. GRPO with four stochastic candidates per prompt,
temperature .7, top_p .8, top_k 20 and a fresh LoRA over frozen merged seed-17
SFT weights. Validate every 30 optimizer steps; a tie or decline stops and keeps
the earliest best checkpoint. No real GRPO updates are part of preparation.

References: [Wasmtime Python API](https://bytecodealliance.github.io/wasmtime-py/)
and [CPython WASI source](https://github.com/vmware-labs/webassembly-language-runtimes).
