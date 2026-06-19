from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_DB = Path(".saturno/brain.sqlite3")


@dataclass(frozen=True)
class Document:
    doc_id: int
    path: str
    title: str
    text: str


class BrainStore:
    def __init__(self, db_path: Path = DEFAULT_DB) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            create table if not exists documents (
                id integer primary key autoincrement,
                path text not null unique,
                title text not null,
                text text not null
            );

            create table if not exists terms (
                term text not null,
                doc_id integer not null,
                count integer not null,
                primary key (term, doc_id),
                foreign key (doc_id) references documents(id) on delete cascade
            );

            create table if not exists classifier (
                label text not null,
                token text not null,
                count integer not null,
                primary key (label, token)
            );

            create table if not exists classifier_meta (
                key text primary key,
                value text not null
            );
            """
        )
        self.conn.commit()

    def upsert_document(self, path: str, title: str, text: str, term_counts: dict[str, int]) -> int:
        with self.conn:
            self.conn.execute(
                """
                insert into documents(path, title, text)
                values (?, ?, ?)
                on conflict(path) do update set title = excluded.title, text = excluded.text
                """,
                (path, title, text),
            )
            row = self.conn.execute("select id from documents where path = ?", (path,)).fetchone()
            doc_id = int(row["id"])
            self.conn.execute("delete from terms where doc_id = ?", (doc_id,))
            self.conn.executemany(
                "insert into terms(term, doc_id, count) values (?, ?, ?)",
                [(term, doc_id, count) for term, count in term_counts.items()],
            )
        return doc_id

    def documents(self) -> list[Document]:
        rows = self.conn.execute("select id, path, title, text from documents order by id").fetchall()
        return [Document(int(row["id"]), row["path"], row["title"], row["text"]) for row in rows]

    def document_count(self) -> int:
        row = self.conn.execute("select count(*) as total from documents").fetchone()
        return int(row["total"])

    def document_frequency(self, term: str) -> int:
        row = self.conn.execute("select count(*) as total from terms where term = ?", (term,)).fetchone()
        return int(row["total"])

    def term_rows(self, terms: Iterable[str]) -> list[sqlite3.Row]:
        terms = list(dict.fromkeys(terms))
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        return self.conn.execute(
            f"""
            select t.term, t.count, d.id, d.path, d.title, d.text
            from terms t
            join documents d on d.id = t.doc_id
            where t.term in ({placeholders})
            """,
            terms,
        ).fetchall()

    def related_terms(self, term: str, limit: int = 20) -> list[tuple[str, int]]:
        rows = self.conn.execute(
            """
            select other.term, sum(other.count) as weight
            from terms anchor
            join terms other on other.doc_id = anchor.doc_id
            where anchor.term = ? and other.term != ?
            group by other.term
            order by weight desc, other.term asc
            limit ?
            """,
            (term, term, limit),
        ).fetchall()
        return [(row["term"], int(row["weight"])) for row in rows]

    def save_classifier(self, label_token_counts: dict[str, dict[str, int]], label_counts: dict[str, int]) -> None:
        with self.conn:
            self.conn.execute("delete from classifier")
            self.conn.execute("delete from classifier_meta")
            rows = []
            for label, token_counts in label_token_counts.items():
                rows.extend((label, token, count) for token, count in token_counts.items())
            self.conn.executemany("insert into classifier(label, token, count) values (?, ?, ?)", rows)
            self.conn.execute(
                "insert into classifier_meta(key, value) values ('label_counts', ?)",
                (json.dumps(label_counts, ensure_ascii=False),),
            )

    def load_classifier(self) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
        rows = self.conn.execute("select label, token, count from classifier").fetchall()
        labels: dict[str, dict[str, int]] = {}
        for row in rows:
            labels.setdefault(row["label"], {})[row["token"]] = int(row["count"])
        meta = self.conn.execute("select value from classifier_meta where key = 'label_counts'").fetchone()
        label_counts = json.loads(meta["value"]) if meta else {}
        return labels, {str(label): int(count) for label, count in label_counts.items()}
