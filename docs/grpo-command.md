# Run the seed-17 GRPO continuation

This job starts from the selected merged seed-17 SFT model (19/32 validation)
and trains a new LoRA adapter on top of it. It uses seed 17 and the train split
only for reward generation. Validation receives only the frozen prompt export;
generated candidates go to the separate evaluator.

Before launch, fill the blank evaluator identity/SSH fields, reward mTLS endpoint,
certificate paths and train-only bindings path in
`configs/grpo-seed17-continuation.json`. The prompt export and parent SFT report
must also exist at the configured paths. The selected model and train data are
hash checked. The run directory and an already mounted, writable persistent
checkpoint mirror are required. The runner stops before training if any of these
inputs are missing or inconsistent.

The example uses the cloud paths for the selected step-25 model and v9 train
split, writes the active run under `/tmp`, and mirrors checkpoints under
`/.platform/state`. Create the prompt-only export at the configured path before
launch. The run directory parent must exist; the checkpoint mirror must be a
different mounted filesystem.

```bash
python3 scripts/train_grpo.py --config configs/grpo-seed17-continuation.json
```

The runner evaluates every 30 optimizer updates. A gain of at least one solved
problem on the same 32 validation problems (3.125 percentage points) resets
patience and updates the best score. One check without that gain stops the run.
Each check records the step, solved count, pass@1, parent model SHA-256, config
SHA-256 and evaluator report. Trainer metrics and the train-only reward group
ledger are appended to JSONL logs. Every 30-step full Trainer checkpoint, including
optimizer, scheduler and RNG state, is sealed and copied to the persistent
mirror. `run-manifest.json`, training logs, validation reports and candidate
files remain in the run directory.

The Trainer has a 999,990-update defensive horizon so an actively improving run
does not stop at an arbitrary short cap. Reaching that horizon is recorded as
`SAFETY_HORIZON_REACHED`, not as a plateau; plateau is the normal stopping rule.

The evaluator aggregate currently identifies the tokenizer/base protocol and
the GRPO adapter but does not attest the merged SFT parent model SHA. The local
run manifest and per-check records bind that SHA, so retain them with the
aggregate reports when interpreting these results. The configured validation
command uses the existing aggregate-only evaluator; adapt its connection fields
to the currently available CPU evaluator. The script does not provision hardware
or launch training until the operator explicitly runs the command.
