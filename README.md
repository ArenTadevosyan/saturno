# Saturno

Saturno is a from-scratch Python + C++ research agent prototype.

The first version deliberately avoids external AI models. It provides:

- document ingestion from `.txt`, `.md`, `.csv`, `.json`, and `.jsonl`;
- a local tokenization and inverted-index search pipeline;
- basic relation extraction from co-occurring terms;
- extractive explanations with source snippets;
- a tiny trainable Naive Bayes text classifier;
- a C++ tokenizer utility for fast token inspection.

## Quick Start

```bash
python3 -m ai_brain.cli ingest data
python3 -m ai_brain.cli ask "your question"
python3 -m ai_brain.cli relate "keyword"
python3 -m ai_brain.cli train-classifier labels.csv
python3 -m ai_brain.cli classify "some text"
```

`labels.csv` format:

```csv
label,text
finance,"invoice payment arrived"
support,"client asks for help"
```

## Build C++ Helper

```bash
c++ -std=c++17 cpp/tokenizer.cpp -O2 -o build/tokenizer
./build/tokenizer "Some text to tokenize"
```

The Python agent does not require the C++ helper yet. It is included as the first native component that can later be expanded into faster indexing and inference.

## Train Own LLM

Saturno includes a first byte-level Transformer that can be trained from scratch without external models.

```bash
pip install -r requirements-training.txt
python3 -m training.train --data data --steps 500
python3 -m training.generate --prompt "Saturno"
```

See `training/README.md` for the NVIDIA L4 server commands.

## Download Training Text

On the GPU server, download a first English public-domain corpus:

```bash
python3 tools/download_gutenberg.py --limit 20
python3 -m training.train --data data/gutenberg --steps 5000
```

Add more book IDs in `data_sources/gutenberg_ids_en.txt` to grow the dataset.
