# Setup before seed 17 GRPO training

**Current status: NOT READY.** The seed-17 run must start from the merged SFT continuation selected at step 25. Its recorded baseline is **19/32** on greedy validation. Use the [run config](../configs/grpo-seed17-continuation.json) and the [training contract](04-grpo-training.md). Do not launch the production runner until every release gate below has evidence.

## 1. Pin and stage the exact inputs on the training node

Use the exact source revision containing the GRPO runner, config, evaluator client and this setup record. Record its Git commit and effective config SHA-256 in the run record. The training node must run that revision; a checkout of an older GitHub revision is not sufficient. Never stage validation references, test cases or evaluator detail reports on the training node.

The exact training split is already in Git. The committed file has 391 rows and LF line endings. A Windows checkout can convert those endings to CRLF and change the file hash. On the Linux node, run the following from the project checkout with the intended run revision checked out. This stages only the train split at the configured path.

```bash
(
  set -eu
  dest=/.platform/state/python-fixer/data/processed/v9
  mkdir -p "$dest"
  tmp=$(mktemp "$dest/train.XXXXXX")
  trap 'rm -f "$tmp"' EXIT
  git show HEAD:verification/evidence/m1-v9/m1-fixtures-v9/train.jsonl > "$tmp"
  printf '%s  %s\n' 3cc3007c724d89692b24573af28f3882aba9407edabc4d07734ad8dfbcc67928 "$tmp" | sha256sum -c -
  mv "$tmp" "$dest/train.jsonl"
)
```

Verify the following against the [parent evaluation record](../reports/evaluations/sft-continuation/corrected-composition-replay/seed17.json).

| Input | Acceptance |
| --- | --- |
| Parent model | Load the tokenizer and model from `/.platform/state/python-fixer-sft-checkpoints/seed-17/selected-merged-step25`. The SHA-256 of `model.safetensors` must be `f55081e7b2860d769ff4e05c641040122b31b3655baa1d9533595f08f3c2c070`. |
| Parent report | Set `parent_report` to its absolute path on the node. The runner resolves relative file paths against the config's directory. Check evaluation ID `83d31d1a-8783-4fed-90bd-e16d56050db0`. |
| Validation prompts | Stage the saved prompt-only export at `prompt_export`. Verify SHA-256 `37d3ec290fdb4a368a9c1a5145da9096d87ea5b701217da7005fd1f8698bd511` and the original ordering of all 32 problems. Keep validation scoring suites on the evaluator. |

The local canonical prompt export is `outputs/sft-validation-continuation/validation-prompts.jsonl`. Stage that exact file and verify its hash on the node; do not regenerate it from a validation dataset there. Stage the parent JSON report at the configured absolute `parent_report` path. The parent model, prompt export and report must all be present before starting either preflight.

## 2. Connect and exercise both scoring services

Use a node-specific copy of the config. Supply absolute paths for certificates, keys and bindings. Keep private key contents out of run logs and Git.

| Service | Setup | Evidence before launch |
| --- | --- | --- |
| Training reward | Configure `reward.endpoint`, `ca`, `certificate`, `key` and `bindings_json` for the isolated reward worker. The frozen bindings must cover every problem ID in the 391-row train split, and each mapping must point only to its train-reward suite. Keep credentials outside Git and logs. | From the trainer, score two train prompts with four candidates each. Verify eight finite rewards in request order, including one group with different rewards. Confirm evaluator-only/test bindings are rejected. Record service failures separately from candidate failures. |
| Greedy validation | Fill in `evaluator_worker_id`, the matching `--worker-id`, SSH identity and pinned known-hosts path in `evaluator_command`. The evaluator client uses SSH to `ubuntu@127.0.0.1:12222`; the platform's reverse tunnel to that loopback port must already be active. The public WebUI mapping at port 10525 is unrelated and is not used. | First replay the merged parent through the same prompt generator and evaluator protocol, with no GRPO update. The evaluator client requires an adapter directory containing `adapter_model.safetensors`; use a verified zero-update/identity LoRA adapter on the merged parent, or document another method that produces the exact merged-parent policy without applying the SFT delta a second time. Require the same 32 prompts, greedy decoding, 60 s wall and 30 s CPU limits, and 19 solved. Record aggregate, identity-adapter hash, parent model hash and policy. Resolve any mismatch before comparing GRPO checkpoints. |

The evaluator identity check does not establish that the reward service works, and the reward check does not establish that validation is reachable. Capture independent success records for both. A TLS or SSH connection error is an infrastructure failure; it must never be converted into a candidate reward or a validation score.

## 3. Verify the trainer and checkpoint storage

Use the project's locked training environment and confirm the required Python, PyTorch, Transformers, TRL and PEFT versions are installed. Confirm CUDA/BF16 works with the selected model. Initialize a fresh LoRA with seed 17 and verify only its parameters are trainable. Use a fresh run directory, a unique preflight run ID, and a writable persistent mirror on a different mounted filesystem as required by the runner. Verify this with `findmnt`/`df` and a write-read-delete probe; directory existence alone is not evidence of persistent storage.

The training contract requires a 2–5 optimizer-update GPU preflight with the selected parent and real reward worker. The current `scripts/train_grpo.py` has no short-run mode: it rejects a reduced `max_steps` and its production callback only validates/checkpoints every 30 updates. Do not weaken that production guard to perform the preflight. Add or select a separate, reviewed preflight entry point that uses the same `make_trainer`, reward client and checkpoint sealing/copy code, but caps itself at 2–5 updates and cannot be mistaken for the production run. The existing random-model CPU smoke is not evidence for this GPU/model preflight.

In that preflight, verify a mixed-reward group produces finite, nonzero gradients and changes only the fresh LoRA adapter. Save and reload trainer state, optimizer, scheduler and RNG, and verify the mirror against the checkpoint manifest. Keep the preflight isolated under a unique run ID; the production initialization remains the original SFT parent. Record preflight duration and observed time spent generating, scoring and updating so the first 30-step block can be estimated.

## 4. Release for training

Mark setup ready only when the run record contains the code revision, effective config hash, verified input hashes, successful reward and validation results, and checkpoint reload evidence. Copy the run record and validation reports to persistent storage alongside the checkpoints. Use the [launch guide](../docs/grpo-command.md) with the filled config. Evaluate every 30 optimizer steps. Step 30 needs **20/32** to continue. At the first tie or decline, stop and select the earlier best, including the SFT parent.

## Current outstanding gates

The committed training split and expected hash are locally verified. The prompt export hash and selected parent report's 19/32 result are also locally verified. The evaluator ID is pinned as `cpu-evaluator-qemu-1` from that report. The current GRPO config still has blank reward endpoint, certificates and bindings. The evaluator SSH identity and known-hosts files exist at the configured persistent paths, but a tunnel probe from the active inference node received `Connection refused` on loopback port 12222. The code and frozen data have since been staged on that node through its FileBrowser tunnel and verified by read-back hashes. The selected model directory exists there, but its weight hash, reward worker, persistent mirror mount separation and full checkpoint reload remain unverified. Setup remains NOT READY until these gates are completed and recorded.
