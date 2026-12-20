"""Binary classification metrics and validation-only threshold selection."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)


def binary_metrics(
    labels: list[int] | np.ndarray,
    malicious_probabilities: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    truth = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(malicious_probabilities, dtype=np.float64)
    if truth.ndim != 1 or probabilities.ndim != 1 or len(truth) != len(probabilities):
        raise ValueError("labels and probabilities must be equal-length one-dimensional arrays")
    if len(truth) == 0:
        raise ValueError("metrics require at least one record")
    if not np.isin(truth, [0, 1]).all():
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probabilities must be finite values in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")

    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    sensitivity = float(tp / (tp + fn)) if tp + fn else 0.0
    precision_curve, recall_curve, _ = precision_recall_curve(truth, probabilities)
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "record_count": int(len(truth)),
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probabilities))
        if len(np.unique(truth)) == 2
        else None,
        "pr_auc": float(auc(recall_curve, precision_curve))
        if len(np.unique(truth)) == 2
        else None,
        "average_precision": float(average_precision_score(truth, probabilities))
        if len(np.unique(truth)) == 2
        else None,
        "specificity": specificity,
        "sensitivity": sensitivity,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "per_class": classification_report(
            truth,
            predictions,
            labels=[0, 1],
            target_names=["normal_tranco_member", "phishing_heuristic_non_member"],
            output_dict=True,
            zero_division=0,
        ),
    }
    return metrics


def select_f1_threshold(
    labels: list[int] | np.ndarray,
    malicious_probabilities: list[float] | np.ndarray,
) -> dict[str, Any]:
    """Choose a threshold using validation labels only, preferring precision on ties."""
    truth = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(malicious_probabilities, dtype=np.float64)
    if len(np.unique(truth)) != 2:
        raise ValueError("threshold selection requires both classes in validation data")
    precision, recall, thresholds = precision_recall_curve(truth, probabilities)
    if not len(thresholds):
        raise ValueError("threshold selection requires non-constant probabilities")
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], np.finfo(float).eps
    )
    best_f1 = float(f1_values.max())
    candidates = np.flatnonzero(np.isclose(f1_values, best_f1, rtol=0.0, atol=1e-12))
    best_index = max(
        candidates,
        key=lambda index: (float(precision[index]), float(thresholds[index])),
    )
    threshold = float(thresholds[best_index])
    return {
        "threshold": threshold,
        "selection_metric": "validation F1; ties prefer higher precision, then higher threshold",
        "validation_metrics": binary_metrics(truth, probabilities, threshold),
    }


def select_balanced_accuracy_threshold(
    labels: list[int] | np.ndarray,
    malicious_probabilities: list[float] | np.ndarray,
) -> dict[str, Any]:
    """Choose a validation threshold that weighs legitimate and phishing recall equally."""
    truth = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(malicious_probabilities, dtype=np.float64)
    binary_metrics(truth, probabilities, threshold=0.5)
    if len(np.unique(truth)) != 2:
        raise ValueError("threshold selection requires both classes in validation data")

    false_positive_rates, true_positive_rates, thresholds = roc_curve(
        truth, probabilities, drop_intermediate=False
    )
    finite = np.isfinite(thresholds)
    thresholds = thresholds[finite]
    specificities = 1.0 - false_positive_rates[finite]
    sensitivities = true_positive_rates[finite]
    balanced_accuracies = (specificities + sensitivities) / 2.0
    best_score = float(balanced_accuracies.max())
    candidates = np.flatnonzero(
        np.isclose(balanced_accuracies, best_score, rtol=0.0, atol=1e-12)
    )
    best_index = max(
        candidates,
        key=lambda index: (
            float(specificities[index]),
            float(thresholds[index]),
        ),
    )
    threshold = float(thresholds[best_index])
    return {
        "threshold": threshold,
        "selection_metric": (
            "validation balanced accuracy; ties prefer higher specificity, "
            "then higher threshold"
        ),
        "balanced_accuracy": best_score,
        "validation_metrics": binary_metrics(truth, probabilities, threshold),
    }
