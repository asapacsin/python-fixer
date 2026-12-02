# Run the three SFT continuations

Use the single entry point after the H200 preflight, split audit, prompt export,
and evaluator connection are ready. Copy `configs/sft-launch.example.json` to a
private launch config, set the current provider `hourly_cost_yuan`, and verify
the paths for the mounted train data and prompt-only validation export.

```bash
python3 scripts/train_sft.py --config /path/to/sft-launch.json
```

The script evaluates each saved adapter first, then calls the existing SFT
continuation runner. That runner saves a full checkpoint, evaluates all 32
validation prompts every 25 updates, records accuracy and failure counts, and
stops at the first valid check that ties or falls below its best score. The launch record is written
to `launch_dir/launch-record.json`; per-seed records and checkpoints use the
configured run and mirror directories.

The launch record reports estimated spend from the supplied hourly rate, not
provider billing. The script refuses an unset rate, a reused launch directory,
or a seed that exits without the `VALIDATION_PLATEAU` stopping status. Any
failure is recorded as interrupted or failed with the seed and error context.

Paths in the example are illustrative: confirm the dataset path and use a run
directory on a different filesystem from the persistent checkpoint mirror.
Relative input paths resolve from the launch config's directory. The supplied
rate is intentionally unset. The completed 2026-12-01 H200 run and its
three-seed validation results are recorded in
`reports/evaluations/sft-continuation/training-run-20261201.md`. The initial
continuation evaluation omitted each parent adapter from the model composition
and was invalid. Corrected scores show improvement for seeds 17 and 43 and a
tie for seed 29. The two improved full merged models are selected; seed 29 keeps
its parent adapter.
