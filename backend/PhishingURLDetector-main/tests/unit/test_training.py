from pathlib import Path

import numpy as np
import pytest

from phishing_url_detector.artifact import load_model
from phishing_url_detector.training import TrainingConfig, calculate_metrics, split_indices, train


def test_group_split_has_no_hostname_overlap() -> None:
    urls = [f"https://h{i}.example.org/{j}" for i in range(40) for j in range(2)]
    labels = np.asarray([i % 2 for i in range(40) for _ in range(2)])
    train_part, val_part, test_part = split_indices(urls, labels, TrainingConfig())
    hosts = [url.split("/")[2] for url in urls]
    groups = [set(hosts[i] for i in part) for part in (train_part, val_part, test_part)]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]


def test_metrics_include_error_rates() -> None:
    result = calculate_metrics(np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.9, 0.2, 0.8]), 0.5)
    assert result["false_positive_rate"] == 0.5
    assert result["false_negative_rate"] == 0.5
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]


def test_training_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "dataset.csv"
    rows = ["URL,label"]
    for i in range(60):
        rows.extend(
            [
                f"https://portal{i}.example.org/help,1",
                f"http://verify-account{i}.example.net/login,0",
            ]
        )
    source.write_text("\n".join(rows), encoding="utf-8")
    configuration = tmp_path / "config.json"
    configuration.write_text(
        Path("configs/training.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    artifact = tmp_path / "model.json"
    metadata = train(source, artifact, configuration)
    assert metadata["test_metrics"]["pr_auc"] >= 0
    assert load_model(artifact).predict("https://example.org/")["model_version"] == "1.0.0"


def test_conflicting_duplicate_labels_rejected(tmp_path: Path) -> None:
    source = tmp_path / "dataset.csv"
    source.write_text(
        "URL,label\nhttps://example.org/,0\nhttps://example.org/,1\n" * 20, encoding="utf-8"
    )
    from phishing_url_detector.training import load_dataset

    with pytest.raises(ValueError):
        load_dataset(source, TrainingConfig())
