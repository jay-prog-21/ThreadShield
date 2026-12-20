"""Configuration for the URL Transformer classifier."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 260
    embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    feedforward_dim: int = 512
    max_sequence_length: int = 256
    dropout: float = 0.1
    num_classes: int = 2
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.num_heads <= 0 or self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by positive num_heads")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.feedforward_dim <= 0:
            raise ValueError("feedforward_dim must be positive")
        if self.max_sequence_length < 2:
            raise ValueError("max_sequence_length must be at least 2")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.num_classes != 2:
            raise ValueError("num_classes must be 2 for binary classification")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be within the vocabulary")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, int | float]) -> "ModelConfig":
        return cls(**values)
