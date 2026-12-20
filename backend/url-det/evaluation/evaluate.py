"""Evaluate a trained URL Transformer checkpoint without loading test data for tuning."""

import json
from pathlib import Path
from typing import Any

import torch

from dataset.dataset_loader import URLDataset
from evaluation.metrics import binary_metrics
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from tokenizer.url_tokenizer import URLTokenizer
from training.trainer import (
    TrainingConfig,
    _data_loader,
    choose_device,
    load_checkpoint,
    predict_probabilities,
)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    csv_path: str | Path,
    tokenizer_path: str | Path,
    *,
    threshold: float = 0.5,
    device: str = "auto",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Trained checkpoint does not exist: {checkpoint_file}")
    selected_device = choose_device(device)
    checkpoint = torch.load(checkpoint_file, map_location=selected_device, weights_only=True)
    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    model = TransformerURLClassifier(model_config).to(selected_device)
    load_checkpoint(checkpoint_file, model, map_location=selected_device)
    tokenizer = URLTokenizer.from_config(tokenizer_path)
    dataset = URLDataset(csv_path, tokenizer, dynamic_padding=True)
    loader = _data_loader(
        dataset,
        TrainingConfig(batch_size=32, device=str(selected_device)),
        shuffle=False,
    )
    labels, probabilities = predict_probabilities(model, loader, selected_device)
    result = binary_metrics(labels, probabilities, threshold)
    result["checkpoint"] = str(checkpoint_file)
    result["dataset"] = str(csv_path)
    result["device"] = str(selected_device)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result
