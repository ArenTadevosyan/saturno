from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE_URLS = [
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
]
START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)


def read_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line.split()[0])
    return ids


def fetch_book(book_id: str, timeout: int = 30) -> str:
    last_error: Exception | None = None
    for template in BASE_URLS:
        url = template.format(id=book_id)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Saturno training data downloader"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except (TimeoutError, urllib.error.URLError) as exc:
            last_error = exc
    raise RuntimeError(f"Could not download Gutenberg book {book_id}: {last_error}")


def clean_gutenberg(text: str) -> str:
    start = START_RE.search(text)
    end = END_RE.search(text)
    if start:
        text = text[start.end() :]
    if end:
        text = text[: end.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Project Gutenberg texts for Saturno training")
    parser.add_argument("--ids", default="data_sources/gutenberg_ids_en.txt")
    parser.add_argument("--out", default="data/gutenberg")
    parser.add_argument("--limit", type=int, default=0, help="0 means all ids")
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    ids = read_ids(Path(args.ids))
    if args.limit > 0:
        ids = ids[: args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ok = 0
    for index, book_id in enumerate(ids, start=1):
        target = out / f"gutenberg_{book_id}.txt"
        if target.exists() and target.stat().st_size > 0:
            print(f"[{index}/{len(ids)}] skip {book_id}")
            ok += 1
            continue
        try:
            text = clean_gutenberg(fetch_book(book_id))
            target.write_text(text, encoding="utf-8")
            print(f"[{index}/{len(ids)}] saved {target} chars={len(text)}")
            ok += 1
        except Exception as exc:
            print(f"[{index}/{len(ids)}] failed {book_id}: {exc}")
        time.sleep(args.sleep)

    print(f"downloaded={ok} total={len(ids)} out={out}")


if __name__ == "__main__":
    main()
