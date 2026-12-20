"""A small, train-free UTF-8 byte tokenizer for URLs."""

import json
from pathlib import Path
from typing import Iterable


class URLTokenizer:
    PAD_TOKEN_ID = 0
    UNK_TOKEN_ID = 1
    CLS_TOKEN_ID = 2
    SEP_TOKEN_ID = 3
    BYTE_OFFSET = 4
    VOCAB_SIZE = BYTE_OFFSET + 256

    def __init__(self, max_length: int = 256) -> None:
        if max_length < 2:
            raise ValueError("max_length must be at least 2 for CLS and SEP tokens")
        self.max_length = max_length

    @property
    def vocab_size(self) -> int:
        return self.VOCAB_SIZE

    def get_config(self) -> dict[str, int | str]:
        return {
            "tokenizer_type": "utf8_byte",
            "max_length": self.max_length,
            "vocab_size": self.vocab_size,
            "pad_token_id": self.PAD_TOKEN_ID,
            "unk_token_id": self.UNK_TOKEN_ID,
            "cls_token_id": self.CLS_TOKEN_ID,
            "sep_token_id": self.SEP_TOKEN_ID,
            "byte_offset": self.BYTE_OFFSET,
        }

    def save_config(self, path: str | Path) -> None:
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(self.get_config(), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def from_config(cls, path: str | Path) -> "URLTokenizer":
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        if config.get("tokenizer_type") != "utf8_byte":
            raise ValueError("Unsupported tokenizer type in configuration")
        if config.get("vocab_size") != cls.VOCAB_SIZE:
            raise ValueError("Tokenizer configuration has an incompatible vocabulary")
        return cls(max_length=int(config["max_length"]))

    def encode(
        self,
        url: str,
        *,
        padding: bool = True,
        truncation: bool = True,
    ) -> dict[str, list[int]]:
        if not isinstance(url, str):
            raise TypeError("url must be a string")
        byte_ids = [
            self.BYTE_OFFSET + byte
            for byte in url.encode("utf-8", errors="replace")
        ]
        token_ids = [self.CLS_TOKEN_ID, *byte_ids, self.SEP_TOKEN_ID]
        if truncation and len(token_ids) > self.max_length:
            token_ids = token_ids[: self.max_length - 1] + [self.SEP_TOKEN_ID]
        elif len(token_ids) > self.max_length:
            raise ValueError("encoded URL exceeds max_length and truncation is disabled")

        attention_mask = [1] * len(token_ids)
        if padding:
            padding_length = self.max_length - len(token_ids)
            token_ids.extend([self.PAD_TOKEN_ID] * padding_length)
            attention_mask.extend([0] * padding_length)
        return {"input_ids": token_ids, "attention_mask": attention_mask}

    def batch_encode(
        self,
        urls: Iterable[str],
        *,
        padding: bool = True,
        truncation: bool = True,
    ) -> dict[str, list[list[int]]]:
        encoded = [
            self.encode(url, padding=padding, truncation=truncation) for url in urls
        ]
        return {
            "input_ids": [item["input_ids"] for item in encoded],
            "attention_mask": [item["attention_mask"] for item in encoded],
        }

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        special_tokens = {
            self.PAD_TOKEN_ID: "<pad>",
            self.UNK_TOKEN_ID: "<unk>",
            self.CLS_TOKEN_ID: "<cls>",
            self.SEP_TOKEN_ID: "<sep>",
        }
        byte_values = bytearray()
        decoded_parts: list[str] = []
        for token_id in token_ids:
            if self.BYTE_OFFSET <= token_id < self.VOCAB_SIZE:
                byte_values.append(token_id - self.BYTE_OFFSET)
            elif token_id in special_tokens:
                if not skip_special_tokens:
                    decoded_parts.append(byte_values.decode("utf-8", errors="replace"))
                    byte_values.clear()
                    decoded_parts.append(special_tokens[token_id])
            else:
                raise ValueError(f"token id is outside the vocabulary: {token_id}")
        decoded_parts.append(byte_values.decode("utf-8", errors="replace"))
        return "".join(decoded_parts)
