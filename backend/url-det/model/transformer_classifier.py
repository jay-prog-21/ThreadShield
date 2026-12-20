"""Randomly initialized Transformer encoder for binary URL classification."""

import torch
from torch import nn

from model.config import ModelConfig


class TransformerURLClassifier(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.token_embeddings = nn.Embedding(
            self.config.vocab_size,
            self.config.embedding_dim,
            padding_idx=self.config.pad_token_id,
        )
        self.position_embeddings = nn.Embedding(
            self.config.max_sequence_length, self.config.embedding_dim
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.embedding_dim,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.num_layers,
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(self.config.dropout)
        self.classifier = nn.Linear(self.config.embedding_dim, self.config.num_classes)
        self.apply(self._initialize_weights)
        with torch.no_grad():
            self.token_embeddings.weight[self.config.pad_token_id].zero_()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.xavier_uniform_(module.in_proj_weight)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length)")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        if input_ids.shape[1] > self.config.max_sequence_length:
            raise ValueError("input sequence exceeds max_sequence_length")
        if torch.any((attention_mask != 0) & (attention_mask != 1)):
            raise ValueError("attention_mask must contain only 0 or 1 values")
        if torch.any(attention_mask.sum(dim=1) == 0):
            raise ValueError("each sequence must contain at least one unmasked token")

        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        embedded = self.token_embeddings(input_ids) + self.position_embeddings(positions)
        encoded = self.encoder(
            self.dropout(embedded),
            src_key_padding_mask=attention_mask == 0,
        )
        return self.classifier(self.dropout(encoded[:, 0]))
