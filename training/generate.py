from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .byte_tokenizer import ByteTokenizer
from .model import ModelConfig, SaturnoLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text with SaturnoLM")
    parser.add_argument("--checkpoint", default="checkpoints/saturno_lm.pt")
    parser.add_argument("--prompt", default="Saturno")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(Path(args.checkpoint), map_location=args.device)
    config = ModelConfig(**checkpoint["config"])
    model = SaturnoLM(config).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = ByteTokenizer()
    ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
    out = model.generate(ids, max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
