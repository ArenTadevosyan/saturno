# Data Sources

Saturno trains on local files in `data/`.

## English Starter Corpus

On the GPU server:

```bash
python3 tools/download_gutenberg.py --limit 20
```

This creates:

```text
data/gutenberg/
```

Then train:

```bash
python3 -m training.train --data data/gutenberg --steps 5000 --block-size 512 --batch-size 32 --layers 8 --heads 8 --embd 512
```

If GPU memory is not enough, use `--batch-size 16`.

To grow the corpus, add more numeric IDs to `data_sources/gutenberg_ids_en.txt`.
