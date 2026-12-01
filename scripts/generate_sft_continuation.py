"""Generate one greedy 32-problem validation candidate set for a saved adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from python_fixer.data.models import messages
try:
    from scripts.export_sft_validation_prompts import parse_prompt_export
except ModuleNotFoundError:  # direct execution puts scripts/ rather than repo root on sys.path
    from export_sft_validation_prompts import parse_prompt_export


def load_prompt_rows(path: Path) -> list[dict]:
    return parse_prompt_export(path.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite candidate file: {args.output}")
    rows = load_prompt_rows(args.data)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True).eval()
    eos_ids = model.generation_config.eos_token_id
    pad_id = model.generation_config.pad_token_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for row in rows:
            prompt = tokenizer.apply_chat_template(
                messages(row), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            prompt_tokens = inputs.input_ids.shape[1]
            torch.cuda.synchronize()
            began = time.perf_counter()
            generated = model.generate(
                **inputs, do_sample=False, max_new_tokens=512,
                eos_token_id=eos_ids, pad_token_id=pad_id,
            )
            torch.cuda.synchronize()
            completion = tokenizer.decode(
                generated[0, prompt_tokens:], skip_special_tokens=False
            ).replace("<|endoftext|>", "")
            raw = completion.encode("utf-8")
            record = {
                "problem_id": row["problem_id"], "completion": completion,
                "candidate_sha256": hashlib.sha256(raw).hexdigest(),
                "generated_tokens": int(generated.shape[1] - prompt_tokens),
                "generation_ms": round((time.perf_counter() - began) * 1000, 2),
                "finish_reason": "eos_or_length",
            }
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(row["problem_id"], record["generated_tokens"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
