"""Reproducible group-split training and held-out evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from phishing_url_detector.artifact import load_model, save_model
from phishing_url_detector.features import FEATURE_NAMES, feature_matrix, hostname_of


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    test_fraction: float = 0.2
    validation_fraction: float = 0.2
    regularization_c: float = 1.0
    max_iterations: int = 1000
    maximum_rows: int = 500000
    maximum_dataset_bytes: int = 134217728

    @classmethod
    def load(cls, path: Path) -> TrainingConfig:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or set(document) != set(cls.__dataclass_fields__):
            raise ValueError("Training config keys do not match the expected schema")
        config = cls(**document)
        if not (0 < config.test_fraction < 0.5 and 0 < config.validation_fraction < 0.5):
            raise ValueError("Split fractions must be in (0, 0.5)")
        if config.regularization_c <= 0 or config.max_iterations < 100:
            raise ValueError("Invalid hyperparameters")
        return config



def load_dataset(path: Path, config: TrainingConfig) -> tuple[list[str], np.ndarray, str]:
    if not path.is_file() or path.stat().st_size > config.maximum_dataset_bytes:
        raise ValueError("Dataset is missing or exceeds the configured byte limit")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    frame = pd.read_csv(
        path,
        usecols=["URL", "label"],
        dtype={"URL": "string", "label": "string"},
        nrows=config.maximum_rows + 1,
        keep_default_na=False,
    )

    if len(frame) > config.maximum_rows or len(frame) < 30:
        raise ValueError("Dataset must have 30 to maximum_rows records")

    if frame["URL"].isna().any() or frame["label"].isna().any():
        raise ValueError("Dataset contains missing values")

    labels = frame["label"].str.strip()

    if not labels.isin(["0", "1"]).all():
        raise ValueError("UCI labels must be 0 (phishing) or 1 (legitimate)")

    frame["label"] = labels

    if frame.groupby("URL")["label"].nunique().gt(1).any():
        raise ValueError("Conflicting labels for a duplicate URL")

    frame = frame.drop_duplicates(subset=["URL"]).reset_index(drop=True)

    valid_indices = []

    for index, url in enumerate(frame["URL"].astype(str)):
        try:
            hostname_of(url)
            valid_indices.append(index)
        except ValueError:
            continue

    skipped_count = len(frame) - len(valid_indices)
    frame = frame.iloc[valid_indices].reset_index(drop=True)

    print(f"Skipped {skipped_count} unsupported URLs.")

    urls = frame["URL"].astype(str).tolist()

    if len(urls) < 30:
        raise ValueError("Not enough valid URLs remaining after filtering")

    targets = (frame["label"] == "0").astype(np.int64).to_numpy()

    if len(np.unique(targets)) != 2:
        raise ValueError("Both classes are required")

    return urls, targets, digest



def split_indices(
    urls: list[str], targets: np.ndarray, config: TrainingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray([hostname_of(url) for url in urls])
    indices = np.arange(len(urls))
    outer = GroupShuffleSplit(n_splits=1, test_size=config.test_fraction, random_state=config.seed)
    train_val, test = next(outer.split(indices, targets, groups))
    relative_validation = config.validation_fraction / (1 - config.test_fraction)
    inner = GroupShuffleSplit(
        n_splits=1, test_size=relative_validation, random_state=config.seed + 1
    )
    train_relative, val_relative = next(
        inner.split(train_val, targets[train_val], groups[train_val])
    )
    train, validation = train_val[train_relative], train_val[val_relative]
    for part in (train, validation, test):
        if len(np.unique(targets[part])) != 2:
            raise ValueError("Each group split needs both classes; add more distinct hostnames")
    return train, validation, test


def calculate_metrics(truth: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = (
        int(value) for value in confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    )
    return {
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "pr_auc": float(average_precision_score(truth, scores)),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": {"legitimate": tn + fp, "phishing": fn + tp},
    }


def train(
    dataset_path: Path, model_path: Path, config_path: Path, version: str = "1.0.0"
) -> dict[str, Any]:
    config = TrainingConfig.load(config_path)
    urls, targets, dataset_digest = load_dataset(dataset_path, config)
    train_idx, val_idx, test_idx = split_indices(urls, targets, config)
    matrix = feature_matrix(urls)
    scaler = StandardScaler().fit(matrix[train_idx])
    train_features = scaler.transform(matrix[train_idx])
    estimator = LogisticRegression(
        C=config.regularization_c,
        max_iter=config.max_iterations,
        class_weight="balanced",
        random_state=config.seed,
    )
    estimator.fit(train_features, targets[train_idx])
    val_scores = estimator.predict_proba(scaler.transform(matrix[val_idx]))[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    threshold = float(max(thresholds, key=lambda x: f1_score(targets[val_idx], val_scores >= x)))
    test_scores = estimator.predict_proba(scaler.transform(matrix[test_idx]))[:, 1]
    metrics = calculate_metrics(targets[test_idx], test_scores, threshold)
    payload: dict[str, Any] = {
        "features": list(FEATURE_NAMES),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "coefficients": estimator.coef_[0].tolist(),
        "intercept": float(estimator.intercept_[0]),
        "threshold": threshold,
        "version": version,
    }
    save_model(model_path, payload)
    load_model(model_path)  # Fail immediately if the artifact cannot be loaded.
    metadata = {
        "model_version": version,
        "dataset_sha256": dataset_digest,
        "config": asdict(config),
        "threshold_selected_on": "validation_f1",
        "split_strategy": "hostname_group_shuffle",
        "split_counts": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        },
        "test_metrics": metrics,
    }
    metadata_path = model_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return metadata
