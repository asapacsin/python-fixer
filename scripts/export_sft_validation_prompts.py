"""Export the frozen validation split as prompts with no evaluator-only fields."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

FULL_VALIDATION_SHA256 = "2b8b2a47ac3686d826ab8b764415cc163efe9b584e02853f4269fadd5c6e8c60"
PROMPT_TEMPLATE_SHA256 = "1024946cb33f9cfa8675ad1ce45c4333867f6cf459dfd91d48f74f2bf00d5a66"
ORDERED_PROBLEM_IDS_SHA256 = "5ee27000ad481892238942786b4f21bc7c537c45e75e3cdece4e16d0c9885022"
PROMPT_EXPORT_SHA256 = "37d3ec290fdb4a368a9c1a5145da9096d87ea5b701217da7005fd1f8698bd511"
FIELDS = ("split", "problem_id", "behavior", "signature", "buggy_code")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_file_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError(f"unexpected bare carriage return in {path}")
    return sha256(raw.replace(b"\r\n", b"\n"))


def canonical_jsonl(rows: list[dict]) -> bytes:
    return ("".join(json.dumps(row, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":")) + "\n" for row in rows)
            .encode("utf-8"))


def parse_prompt_export(raw: bytes) -> list[dict]:
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError("prompt export contains a bare carriage return")
    if sha256(raw) != PROMPT_EXPORT_SHA256:
        raise ValueError("prompt export hash differs from the frozen prompt-only export")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if (len(rows) != 32 or any(not isinstance(row, dict) or set(row) != set(FIELDS)
                               for row in rows)
            or any(row.get("split") != "validation" for row in rows)
            or any(not all(isinstance(row.get(field), str) for field in FIELDS) for row in rows)
            or len({row["problem_id"] for row in rows}) != 32):
        raise ValueError("expected 32 unique prompt-only validation rows with the exact field allowlist")
    ids_hash = sha256("\n".join(row["problem_id"] for row in rows).encode("utf-8"))
    if ids_hash != ORDERED_PROBLEM_IDS_SHA256:
        raise ValueError("ordered validation problem IDs differ from the frozen prompt export")
    return rows


def export_prompts(validation_jsonl: Path, template: Path) -> tuple[list[dict], dict]:
    if normalized_file_sha256(validation_jsonl) != FULL_VALIDATION_SHA256:
        raise ValueError("full validation dataset hash differs from the frozen v9 split")
    template_bytes = template.read_bytes()
    if b"\r" in template_bytes.replace(b"\r\n", b""):
        raise ValueError("repair template contains a bare carriage return")
    template_hash = sha256(template_bytes.replace(b"\r\n", b"\n"))
    if template_hash != PROMPT_TEMPLATE_SHA256:
        raise ValueError("repair prompt template hash differs from the frozen template")

    rows = []
    for line_number, line in enumerate(validation_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        source = json.loads(line)
        if not isinstance(source, dict) or any(field not in source for field in FIELDS):
            raise ValueError(f"validation row {line_number} is missing prompt fields")
        if source["split"] != "validation" or not all(
            isinstance(source[field], str) for field in FIELDS
        ):
            raise ValueError(f"validation row {line_number} has invalid prompt fields")
        rows.append({field: source[field] for field in FIELDS})
    if len(rows) != 32 or len({row["problem_id"] for row in rows}) != 32:
        raise ValueError("expected 32 unique frozen validation prompt rows")
    ids_hash = sha256("\n".join(row["problem_id"] for row in rows).encode("utf-8"))
    if ids_hash != ORDERED_PROBLEM_IDS_SHA256:
        raise ValueError("ordered validation problem IDs differ from the frozen split")
    content = canonical_jsonl(rows)
    export_hash = sha256(content)
    if export_hash != PROMPT_EXPORT_SHA256:
        raise ValueError("prompt export differs from the frozen canonical prompt export")
    manifest = {
        "schema_version": 1,
        "source_validation_sha256": FULL_VALIDATION_SHA256,
        "prompt_template_sha256": template_hash,
        "ordered_problem_ids_sha256": ids_hash,
        "prompt_export_sha256": export_hash,
        "rows": len(rows),
        "fields": list(FIELDS),
    }
    return rows, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-jsonl", type=Path, required=True,
                        help="trusted full frozen validation partition")
    parser.add_argument("--template", type=Path, required=True,
                        help="frozen repair prompt template")
    parser.add_argument("--output", type=Path, required=True,
                        help="prompt-only JSONL written for GPU inference")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".manifest.json").exists():
        raise FileExistsError("refusing to overwrite prompt export or its manifest")
    rows, manifest = export_prompts(args.validation_jsonl, args.template)
    content = canonical_jsonl(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, args.output)
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
