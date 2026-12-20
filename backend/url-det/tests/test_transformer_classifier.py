import unittest

import torch
from torch import nn

from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier


def small_config() -> ModelConfig:
    return ModelConfig(
        embedding_dim=16,
        num_heads=4,
        num_layers=2,
        feedforward_dim=32,
        max_sequence_length=8,
        dropout=0.0,
    )


class TransformerClassifierTests(unittest.TestCase):
    def test_output_shape_and_random_initialization(self) -> None:
        first = TransformerURLClassifier(small_config())
        second = TransformerURLClassifier(small_config())
        input_ids = torch.tensor([[2, 14, 3, 0], [2, 18, 19, 3]])
        attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

        self.assertEqual(first(input_ids, attention_mask).shape, (2, 2))
        self.assertFalse(
            torch.equal(first.classifier.weight, second.classifier.weight)
        )
        self.assertTrue(torch.equal(first.token_embeddings.weight[0], torch.zeros(16)))

    def test_padding_mask_prevents_padded_tokens_affecting_logits(self) -> None:
        model = TransformerURLClassifier(small_config()).eval()
        attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
        first_ids = torch.tensor([[2, 22, 3, 0, 0]])
        changed_padding_ids = torch.tensor([[2, 22, 3, 47, 91]])

        with torch.no_grad():
            first_logits = model(first_ids, attention_mask)
            second_logits = model(changed_padding_ids, attention_mask)
        self.assertTrue(torch.allclose(first_logits, second_logits, atol=1e-6))

    def test_invalid_masks_and_sequence_lengths_are_rejected(self) -> None:
        model = TransformerURLClassifier(small_config())
        with self.assertRaises(ValueError):
            model(torch.ones((1, 2), dtype=torch.long), torch.zeros((1, 2)))
        with self.assertRaises(ValueError):
            model(torch.ones((1, 9), dtype=torch.long), torch.ones((1, 9)))

    def test_padding_mask_is_passed_to_transformer_encoder(self) -> None:
        model = TransformerURLClassifier(small_config())

        class EncoderSpy(nn.Module):
            def forward(self, source: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
                self.padding_mask = kwargs["src_key_padding_mask"]
                return source

        spy = EncoderSpy()
        model.encoder = spy
        model(torch.tensor([[2, 3, 0]]), torch.tensor([[1, 1, 0]]))
        self.assertTrue(
            torch.equal(spy.padding_mask, torch.tensor([[False, False, True]]))
        )


if __name__ == "__main__":
    unittest.main()
