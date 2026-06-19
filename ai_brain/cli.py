from __future__ import annotations

import argparse
from pathlib import Path

from .agent import answer_question, explain_terms
from .classifier import classify, train_classifier
from .ingest import ingest_path
from .storage import BrainStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="saturno")
    parser.add_argument("--db", default=".saturno/brain.sqlite3", help="Path to local brain database")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index local documents")
    ingest.add_argument("path", help="File or directory to ingest")

    ask = sub.add_parser("ask", help="Ask a question over local indexed data")
    ask.add_argument("question")

    relate = sub.add_parser("relate", help="Show related local terms")
    relate.add_argument("text")

    train = sub.add_parser("train-classifier", help="Train a local Naive Bayes classifier")
    train.add_argument("csv_path")

    predict = sub.add_parser("classify", help="Classify text with the local classifier")
    predict.add_argument("text")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    store = BrainStore(Path(args.db))
    try:
        if args.command == "ingest":
            total = ingest_path(Path(args.path), store)
            print(f"Indexed {total} document(s).")
        elif args.command == "ask":
            print(answer_question(args.question, store))
        elif args.command == "relate":
            print(explain_terms(args.text, store))
        elif args.command == "train-classifier":
            total = train_classifier(Path(args.csv_path), store)
            print(f"Trained classifier on {total} example(s).")
        elif args.command == "classify":
            for label, probability in classify(args.text, store):
                print(f"{label}\t{probability:.4f}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
