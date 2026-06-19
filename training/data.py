from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .byte_tokenizer import ByteTokenizer


SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".jsonl"}


def read_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            return "\n".join(" | ".join(row) for row in csv.reader(handle))
    if suffix == ".json":
        return json.dumps(json.loads(path.read_text(encoding="utf-8", errors="replace")), ensure_ascii=False)
    if suffix == ".jsonl":
        lines = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                lines.append(json.dumps(json.loads(line), ensure_ascii=False))
        return "\n".join(lines)
    raise ValueError(f"Unsupported file type: {path}")


def load_corpus(root: Path) -> str:
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES)
    chunks = [read_text(path).strip() for path in paths]
    return "\n\n".join(chunk for chunk in chunks if chunk)


class LanguageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, text: str, tokenizer: ByteTokenizer, block_size: int) -> None:
        tokens = tokenizer.encode(text)
        if len(tokens) <= block_size:
            raise ValueError("Corpus is too small for the selected block_size")
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[index : index + self.block_size + 1]
        return chunk[:-1], chunk[1:]
