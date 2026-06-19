# Saturno Training

This folder trains Saturno's own small language model from scratch.

It does not download or load external models. The tokenizer is byte-level and local.

## Server Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-training.txt
```

Check GPU:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## Data

Put training files into `data/`.

Supported formats:

- `.txt`
- `.md`
- `.csv`
- `.json`
- `.jsonl`

Start with clean text. More clean text is better than noisy text.

## Small First Run

```bash
python3 -m training.train --data data --steps 500 --block-size 256 --batch-size 32 --layers 4 --heads 4 --embd 256
```

Generate:

```bash
python3 -m training.generate --checkpoint checkpoints/saturno_lm.pt --prompt "Saturno"
```

## Bigger L4 Run

For NVIDIA L4 24GB, try this after the small run works:

```bash
python3 -m training.train --data data/gutenberg --steps 10000 --block-size 512 --batch-size 32 --layers 8 --heads 8 --embd 512 --lr 3e-4
```

If CUDA memory runs out, lower `--batch-size` first.

## Continue Training

`--steps` means new steps to add in the current run.

```bash
python3 -m training.train --data data/gutenberg --resume checkpoints/saturno_lm.pt --start-step 5000 --steps 15000 --out checkpoints/saturno_lm.pt --batch-size 32 --lr 2e-4
```

This keeps the same model size and improves the existing weights.

## More Books

Download more Project Gutenberg texts on the server:

```bash
python3 tools/download_gutenberg.py --limit 80
```

Then continue training from the saved checkpoint.
