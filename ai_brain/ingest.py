from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .storage import BrainStore
from .tokenizer import meaningful_tokens


SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".jsonl"}


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            return "\n".join(" | ".join(row) for row in csv.reader(handle))
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(data, ensure_ascii=False, indent=2)
    if suffix == ".jsonl":
        lines = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                lines.append(json.dumps(json.loads(line), ensure_ascii=False))
        return "\n".join(lines)
    raise ValueError(f"Unsupported file type: {path}")


def iter_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_SUFFIXES else []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES)


def ingest_path(root: Path, store: BrainStore) -> int:
    total = 0
    for path in iter_files(root):
        text = read_text(path)
        terms = Counter(meaningful_tokens(text))
        if not terms:
            continue
        store.upsert_document(str(path), path.stem, text, dict(terms))
        total += 1
    return total
