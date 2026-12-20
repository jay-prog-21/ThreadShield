"""Train, select a validation threshold, and evaluate the untouched test split once."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from dataset.dataset_loader import URLDataset
from evaluation.metrics import binary_metrics, select_balanced_accuracy_threshold
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from tokenizer.url_tokenizer import URLTokenizer
from dataset.url_utils import _file_sha256
from training.trainer import (
    TrainingConfig,
    _data_loader,
    choose_device,
    load_checkpoint,
    predict_probabilities,
    train_model,
)


def run_training(
    data_dir: Path,
    model_dir: Path,
    report_dir: Path,
    *,
    model_config: ModelConfig,
    training_config: TrainingConfig,
) -> dict[str, Any]:
    train_csv = data_dir / "train.csv"
    validation_csv = data_dir / "validation.csv"
    test_csv = data_dir / "test.csv"
    for path in (train_csv, validation_csv, test_csv):
        if not path.is_file():
            raise FileNotFoundError(f"Required prepared split does not exist: {path}")
    provenance_path = data_dir / "dataset_report.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f"Tranco-only dataset report does not exist: {provenance_path}"
        )
    dataset_report = json.loads(provenance_path.read_text(encoding="utf-8"))
    if dataset_report.get("dataset_version") != "tranco_only_membership_heuristic":
        raise ValueError("Training data report is not for the Tranco-only heuristic")
    source_policy = dataset_report.get("source_policy", {})
    reported_source = source_policy.get("only_dataset_source")
    if not reported_source or Path(reported_source).resolve() != Path(
        "dataset/raw/tranco/tranco_YZQXG.csv"
    ).resolve():
        raise ValueError("Training data report does not identify the Tranco source")
    if source_policy.get("external_datasets_used") != []:
        raise ValueError("Training data report lists a non-Tranco dataset source")
    if source_policy.get("labels_imported_from_external_sources") is not False:
        raise ValueError("Training data report does not verify Tranco-only labels")
    tranco_source = Path("dataset/raw/tranco/tranco_YZQXG.csv")
    if not tranco_source.is_file():
        raise FileNotFoundError(f"Tranco source file does not exist: {tranco_source}")
    expected_source_hash = dataset_report.get("tranco_source", {}).get("sha256")
    if expected_source_hash != _file_sha256(tranco_source):
        raise ValueError("Prepared dataset does not match the current Tranco source")
    output_hashes = dataset_report.get("output_sha256", {})
    for split_name, split_path in (
        ("train", train_csv),
        ("validation", validation_csv),
        ("test", test_csv),
    ):
        if output_hashes.get(split_name) != _file_sha256(split_path):
            raise ValueError(f"{split_name} split does not match the prepared report")
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model_config.json").write_text(
        json.dumps(model_config.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    training_result = train_model(
        train_csv,
        validation_csv,
        model_dir,
        model_config=model_config,
        training_config=training_config,
        resume_from=None,
    )
    device = choose_device(training_result["device"])
    tokenizer_path = Path(training_result["tokenizer_config"])
    tokenizer = URLTokenizer.from_config(tokenizer_path)
    model = TransformerURLClassifier(model_config).to(device)
    load_checkpoint(training_result["best_checkpoint"], model, map_location=device)

    eval_config = TrainingConfig(batch_size=training_config.batch_size, device=str(device))
    validation_dataset = URLDataset(validation_csv, tokenizer, dynamic_padding=True)
    validation_loader = _data_loader(validation_dataset, eval_config, shuffle=False)
    validation_labels, validation_probabilities = predict_probabilities(
        model, validation_loader, device
    )
    threshold_selection = select_balanced_accuracy_threshold(
        validation_labels, validation_probabilities
    )
    threshold = threshold_selection["threshold"]
    validation_report = {
        "threshold_selection": threshold_selection,
        "metrics_at_selected_threshold": binary_metrics(
            validation_labels, validation_probabilities, threshold
        ),
        "checkpoint": training_result["best_checkpoint"],
    }
    (report_dir / "validation_metrics.json").write_text(
        json.dumps(validation_report, indent=2) + "\n", encoding="utf-8"
    )
    (model_dir / "classification_threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "selection_source": "validation split only",
                "selection_rule": threshold_selection["selection_metric"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    test_dataset = URLDataset(test_csv, tokenizer, dynamic_padding=True)
    test_loader = _data_loader(test_dataset, eval_config, shuffle=False)
    test_labels, test_probabilities = predict_probabilities(model, test_loader, device)
    test_report = binary_metrics(test_labels, test_probabilities, threshold)
    test_report.update(
        {
            "checkpoint": training_result["best_checkpoint"],
            "dataset": str(test_csv),
            "threshold_selected_on": str(validation_csv),
            "evaluation_note": (
                "Untouched test split evaluated after checkpoint and threshold "
                "selection. Metrics measure agreement with Tranco-membership "
                "heuristic labels, not verified real-world phishing."
            ),
            "label_semantics": "Tranco registrable-domain membership heuristic",
            "only_dataset_source": str(tranco_source),
        }
    )
    (report_dir / "test_metrics.json").write_text(
        json.dumps(test_report, indent=2) + "\n", encoding="utf-8"
    )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    summary = {
        "training_mode": "fresh_random_initialization",
        "label_semantics": (
            "Tranco-membership heuristic; synthetic absent domains are not "
            "verified phishing URLs."
        ),
        "only_dataset_source": str(tranco_source),
        "training": training_result,
        "threshold": threshold,
        "parameter_count": parameter_count,
        "model_config": model_config.to_dict(),
        "tokenizer_config": str(tokenizer_path),
        "dataset_preparation_report": str(provenance_path),
        "reproducibility": {
            "seed": training_config.seed,
            "training_config": training_config.__dict__,
        },
        "validation_metrics_path": str(report_dir / "validation_metrics.json"),
        "test_metrics_path": str(report_dir / "test_metrics.json"),
    }
    (report_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best checkpoint: {training_result['best_checkpoint']}")
    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Test metrics: {json.dumps(test_report, sort_keys=True)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset/processed/tranco_only"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/tranco_only"),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/tranco_only"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")

    parser.add_argument("--max-sequence-length", type=int, default=192)
    args = parser.parse_args()
    model_config = ModelConfig(
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        max_sequence_length=args.max_sequence_length,
        dropout=0.15,
    )
    training_config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=args.device,
        num_workers=args.num_workers,
    )
    run_training(
        args.data_dir,
        args.model_dir,
        args.report_dir,
        model_config=model_config,
        training_config=training_config,
    )


if __name__ == "__main__":
    main()
