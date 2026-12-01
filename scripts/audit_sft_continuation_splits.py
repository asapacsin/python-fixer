"""Audit frozen v9 train/validation/test separation without exporting test rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from pathlib import Path

from python_fixer.data.models import load_problems

EXPECTED = {
    "train": (391, "3cc3007c724d89692b24573af28f3882aba9407edabc4d07734ad8dfbcc67928"),
    "validation": (32, "2b8b2a47ac3686d826ab8b764415cc163efe9b584e02853f4269fadd5c6e8c60"),
    "test": (30, "2f656913b1d80f0ae02a488856927201842cf3595c04b6f1313897b396b18ba9"),
}


def sha256(path: Path) -> str:
    raw = path.read_bytes()
    if b"\r" in raw.replace(b"\r\n", b""):
        raise ValueError(f"unexpected bare carriage return in {path}")
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def normalized_code_hash(code: str) -> str:
    normalized = "\n".join(line.rstrip() for line in textwrap.dedent(code).replace("\r\n", "\n").splitlines()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in EXPECTED:
        parser.add_argument(f"--{split}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {name: getattr(args, name) for name in EXPECTED}
    rows = {name: load_problems(path) for name, path in paths.items()}
    summary = {}
    for split, (count, expected_hash) in EXPECTED.items():
        if len(rows[split]) != count or any(row["split"] != split for row in rows[split]):
            raise ValueError(f"{split} row count or split labels do not match the frozen manifest")
        actual_hash = sha256(paths[split])
        if actual_hash != expected_hash:
            raise ValueError(f"{split} bytes differ from the frozen v9 hash")
        summary[split] = {
            "rows": count, "sha256_lf_normalized": actual_hash,
            "raw_file_sha256": hashlib.sha256(paths[split].read_bytes()).hexdigest(),
        }

    identity_fields = ("problem_id", "source_function_id", "source_family_id")
    code_hashes = {}
    for split in EXPECTED:
        code_hashes[split] = {
            normalized_code_hash(row[field])
            for row in rows[split] for field in ("buggy_code", "reference_code")
        }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for key in identity_fields:
            overlap = {row[key] for row in rows[left]} & {row[key] for row in rows[right]}
            if overlap:
                raise ValueError(f"{left}/{right} overlap for {key} ({len(overlap)} values)")
        code_overlap = code_hashes[left] & code_hashes[right]
        if code_overlap:
            raise ValueError(f"exact normalized code overlaps {left}/{right} ({len(code_overlap)} hashes)")

    report = {
        "status": "PASS",
        "audit": "FROZEN_V9_SPLIT_DISJOINTNESS",
        "identity_fields_checked_pairwise": list(identity_fields),
        "code_fields_checked": ["buggy_code", "reference_code"],
        "data_hash_normalization": "CRLF converted to LF before historical SHA-256 comparison",
        "code_normalization": "dedent, LF line endings, trailing whitespace stripped per line",
        "splits": summary,
        "test_rows_exported": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
