from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from .byte_tokenizer import ByteTokenizer
from .data import LanguageDataset, load_corpus
from .model import ModelConfig, SaturnoLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Saturno's own byte-level language model")
    parser.add_argument("--data", default="data", help="Folder or file with training text")
    parser.add_argument("--out", default="checkpoints/saturno_lm.pt", help="Checkpoint output path")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embd", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def estimate_loss(model: SaturnoLM, loader: DataLoader, device: str, batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= batches:
            break
        _, loss = model(x.to(device), y.to(device))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    args = parse_args()
    tokenizer = ByteTokenizer()
    text = load_corpus(Path(args.data))
    dataset = LanguageDataset(text, tokenizer, args.block_size)
    val_size = max(1, int(len(dataset) * 0.05))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embd,
        dropout=args.dropout,
    )
    model = SaturnoLM(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    use_amp = args.device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(f"device={args.device} chars={len(text)} examples={len(dataset)} params={sum(p.numel() for p in model.parameters()):,}")
    step = 0
    while step < args.steps:
        for x, y in train_loader:
            x = x.to(args.device)
            y = y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            if step == 1 or step % args.eval_every == 0:
                val_loss = estimate_loss(model, val_loader, args.device)
                print(f"step={step} train_loss={loss.item():.4f} val_loss={val_loss:.4f}")
            if step >= args.steps:
                break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(), out)
    print(f"saved={out}")


if __name__ == "__main__":
    main()
