import csv
import tempfile
import unittest
from pathlib import Path

import torch

from evaluation.evaluate import evaluate_checkpoint
from evaluation.metrics import (
    binary_metrics,
    select_balanced_accuracy_threshold,
    select_f1_threshold,
)
from dataset.dataset_loader import URLDataset
from model.config import ModelConfig
from model.transformer_classifier import TransformerURLClassifier
from training.early_stopping import EarlyStopping
from tokenizer.url_tokenizer import URLTokenizer
from training.trainer import (
    TrainingConfig,
    _collate_trimmed,
    load_checkpoint,
    train_model,
)


class TrainingAndMetricsTests(unittest.TestCase):
    def test_dynamic_padding_stacks_only_batch_maximum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["url", "label"])
                writer.writerow(["https://a.test/", 0])
                writer.writerow(["https://longer.test/path", 1])
            dataset = URLDataset(
                path, URLTokenizer(max_length=32), dynamic_padding=True
            )
            batch = _collate_trimmed([dataset[0], dataset[1]])
            self.assertEqual(batch["input_ids"].shape[1], 26)
            self.assertEqual(batch["attention_mask"][0].sum().item(), 17)
            self.assertEqual(batch["attention_mask"][1].sum().item(), 26)

    def test_metrics_and_validation_threshold_selection(self) -> None:
        labels = [0, 0, 1, 1]
        probabilities = [0.1, 0.4, 0.6, 0.9]
        metrics = binary_metrics(labels, probabilities, threshold=0.5)
        self.assertEqual(metrics["confusion_matrix"], {
            "true_negative": 2,
            "false_positive": 0,
            "false_negative": 0,
            "true_positive": 2,
        })
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)
        selected = select_f1_threshold(labels, probabilities)
        self.assertEqual(selected["validation_metrics"]["f1"], 1.0)
        self.assertEqual(selected["selection_metric"].split(";")[0], "validation F1")

    def test_balanced_threshold_selection_does_not_ignore_minority_legitimate_class(self) -> None:
        labels = [0] * 6 + [1] * 100
        probabilities = [
            0.96,
            0.97,
            0.98,
            0.99,
            0.994,
            0.999,
            0.9527,
            *([0.9999] * 99),
        ]
        selected = select_balanced_accuracy_threshold(labels, probabilities)
        metrics = selected["validation_metrics"]

        self.assertIn("balanced accuracy", selected["selection_metric"])
        self.assertGreater(metrics["specificity"], 0.0)
        self.assertGreater(metrics["sensitivity"], 0.9)
        self.assertGreater(selected["balanced_accuracy"], 0.9)

    def test_early_stopping_tracks_non_improving_epochs(self) -> None:
        stopping = EarlyStopping(patience=2, min_delta=0.01)
        self.assertEqual(stopping.update(0.5), (True, False))
        self.assertEqual(stopping.update(0.505), (False, False))
        self.assertEqual(stopping.update(0.49), (False, True))

    def test_checkpoint_round_trip_and_one_epoch_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_csv = root / "train.csv"
            validation_csv = root / "validation.csv"
            for path, rows in (
                (
                    train_csv,
                    [
                        ("https://bad.example/a", 1),
                        ("https://good.example/b", 0),
                        ("https://phish.test/login", 1),
                        ("https://safe.test/", 0),
                    ],
                ),
                (
                    validation_csv,
                    [
                        ("https://evil.invalid/x", 1),
                        ("https://ok.invalid/y", 0),
                    ],
                ),
            ):
                with path.open("w", encoding="utf-8", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(["url", "label"])
                    writer.writerows(rows)

            model_config = ModelConfig(
                embedding_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
                max_sequence_length=32,
                dropout=0.0,
            )
            result = train_model(
                train_csv,
                validation_csv,
                root / "model",
                model_config=model_config,
                training_config=TrainingConfig(
                    seed=5,
                    batch_size=2,
                    epochs=1,
                    patience=1,
                    device="cpu",
                ),
            )
            self.assertTrue(Path(result["best_checkpoint"]).is_file())
            self.assertTrue(Path(result["last_checkpoint"]).is_file())
            resumed = train_model(
                train_csv,
                validation_csv,
                root / "model",
                model_config=model_config,
                training_config=TrainingConfig(
                    seed=5,
                    batch_size=2,
                    epochs=2,
                    patience=1,
                    device="cpu",
                ),
                resume_from=result["last_checkpoint"],
            )
            self.assertEqual(resumed["epochs_completed"], 2)
            model = TransformerURLClassifier(model_config)
            checkpoint = load_checkpoint(resumed["best_checkpoint"], model)
            self.assertGreaterEqual(checkpoint["epoch"], 1)
            self.assertEqual(result["device"], "cpu")
            evaluation = evaluate_checkpoint(
                resumed["best_checkpoint"],
                validation_csv,
                resumed["tokenizer_config"],
                device="cpu",
            )
            self.assertEqual(evaluation["record_count"], 2)


if __name__ == "__main__":
    unittest.main()
