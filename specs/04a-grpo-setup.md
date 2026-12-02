# Seed 17 GRPO setup

The default command and its runtime prerequisite are in the [launch guide](../docs/grpo-command.md). The selected parent is the merged seed 17 SFT model at step 25. Its reference score is 19/32 with greedy decoding.

The runner restores missing training rows and the prompt export from the frozen v9 checkout, verifies their hashes, and checks the model and tokenizer against the parent protocol. It scores training candidates with train suites only. Validation uses the frozen 32 validation suites only after checkpointing, with 60 seconds wall time and 30 seconds CPU time. The full run uses the [registered selection rule](04-grpo-training.md).

The direct scorer replaces the two separately managed application services with the existing Docker sandbox interface. Candidate execution stays inside runsc on a dedicated CPU guest. The trainer-side scoring controller can read validation fixtures for checkpoint comparison. Only prompt fields are passed to the generator. This mode does not claim evaluator-side secrecy of the exploratory validation fixtures. Sealed test data are outside this run.

The previous node staging covered the train file, prompt export, and SFT record. The updated entry point, CPU guest Docker context, GPU runtime and checkpoint reload have not been verified together on a live training node.
