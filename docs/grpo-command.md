# Run seed 17 GRPO

From the current checkout in the training environment, run one command:

```sh
python scripts/train_grpo.py
```

The script stages missing v9 inputs from the checkout, checks the selected merged SFT weights and tokenizer, exercises the scorer on a known fix and a known failure, then trains a fresh seed 17 LoRA adapter. To run only the input, sandbox and GPU checks, append `--check`.

The scorer uses the Docker context named `python-fixer-cpu` to run candidates inside gVisor on the isolated CPU guest. That context must already point to the guest's authenticated Docker SSH endpoint, with the pinned image and runsc installed there. The command does not provision the guest. The configured context can be changed in the run JSON. Neither of the previous reward or validation port forwards is used.

Each 30-step checkpoint is saved and mirrored before greedy evaluation on all 32 frozen validation problems. The initial best is the seed 17 SFT parent at 19/32. At the first tie or decline the run stops. The persistent run manifest identifies the selected model or checkpoint.
