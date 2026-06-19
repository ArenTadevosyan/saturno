from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+(?:[-_][A-Za-zА-Яа-яЁё0-9]+)?", re.UNICODE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "for", "from", "in", "is",
    "of", "on", "or", "the", "to", "with",
    "и", "в", "во", "на", "не", "с", "со", "что", "это", "для", "как", "по",
}


@dataclass(frozen=True)
class Token:
    value: str
    position: int


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def meaningful_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if len(token) > 1 and token not in STOPWORDS]


def positioned_tokens(text: str) -> list[Token]:
    return [Token(match.group(0).lower(), match.start()) for match in TOKEN_RE.finditer(text)]
