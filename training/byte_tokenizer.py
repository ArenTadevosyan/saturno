from __future__ import annotations


PAD = 0
BOS = 1
EOS = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id = PAD
    bos_id = BOS
    eos_id = EOS

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        ids = [byte + BYTE_OFFSET for byte in text.encode("utf-8", errors="replace")]
        if add_special:
            return [BOS, *ids, EOS]
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytes(token - BYTE_OFFSET for token in ids if token >= BYTE_OFFSET)
        return raw.decode("utf-8", errors="replace")
