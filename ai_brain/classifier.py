from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

from .storage import BrainStore
from .tokenizer import tokenize


def train_classifier(csv_path: Path, store: BrainStore) -> int:
    label_token_counts: dict[str, Counter[str]] = {}
    label_counts: Counter[str] = Counter()

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if "label" not in (reader.fieldnames or []) or "text" not in (reader.fieldnames or []):
            raise ValueError("CSV must contain 'label' and 'text' columns")
        for row in reader:
            label = row["label"].strip()
            text = row["text"].strip()
            if not label or not text:
                continue
            label_counts[label] += 1
            label_token_counts.setdefault(label, Counter()).update(tokenize(text))

    store.save_classifier(
        {label: dict(counts) for label, counts in label_token_counts.items()},
        dict(label_counts),
    )
    return sum(label_counts.values())


def classify(text: str, store: BrainStore) -> list[tuple[str, float]]:
    label_token_counts, label_counts = store.load_classifier()
    if not label_counts:
        raise ValueError("Classifier is not trained yet")

    tokens = tokenize(text)
    vocabulary = {token for counts in label_token_counts.values() for token in counts}
    vocab_size = max(len(vocabulary), 1)
    total_examples = sum(label_counts.values())
    scores: list[tuple[str, float]] = []

    for label, example_count in label_counts.items():
        token_counts = label_token_counts.get(label, {})
        label_total = sum(token_counts.values())
        score = math.log(example_count / total_examples)
        for token in tokens:
            score += math.log((token_counts.get(token, 0) + 1) / (label_total + vocab_size))
        scores.append((label, score))

    best = max(score for _, score in scores)
    exp_scores = [(label, math.exp(score - best)) for label, score in scores]
    norm = sum(score for _, score in exp_scores) or 1.0
    return sorted(((label, score / norm) for label, score in exp_scores), key=lambda item: item[1], reverse=True)
