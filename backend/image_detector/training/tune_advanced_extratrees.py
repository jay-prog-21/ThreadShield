import json
import time
import numpy as np

from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "advanced_training"
MODELS = ROOT / "models"

train = np.load(REPORTS / "train_431_features.npz")
valid = np.load(REPORTS / "validation_431_features.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = valid["X"], valid["y"]

experiments = [
    {"n_estimators": 400, "max_features": 0.5, "min_samples_leaf": 1, "max_depth": 40},
    {"n_estimators": 600, "max_features": 0.7, "min_samples_leaf": 1, "max_depth": 40},
    {"n_estimators": 800, "max_features": 0.9, "min_samples_leaf": 1, "max_depth": 40},
    {"n_estimators": 600, "max_features": 0.7, "min_samples_leaf": 2, "max_depth": 30},
    {"n_estimators": 600, "max_features": 0.7, "min_samples_leaf": 2, "max_depth": 40},
    {"n_estimators": 600, "max_features": 0.7, "min_samples_leaf": 2, "max_depth": None},
    {"n_estimators": 600, "max_features": 0.7, "min_samples_leaf": 3, "max_depth": 40},
    {"n_estimators": 600, "max_features": 0.9, "min_samples_leaf": 2, "max_depth": 40},
]

results = []

for number, params in enumerate(experiments, 1):
    print(f"\nExperiment {number}/{len(experiments)}: {params}", flush=True)
    start = time.time()

    model = ExtraTreesClassifier(
        **params,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "experiment": number,
        "parameters": params,
        "features": X_train.shape[1],
        "accuracy": float(accuracy_score(y_val, predictions)),
        "precision": float(precision_score(y_val, predictions, zero_division=0)),
        "recall": float(recall_score(y_val, predictions, zero_division=0)),
        "f1": float(f1_score(y_val, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "false_positive_rate": float(fp / (fp + tn)),
        "training_seconds": round(time.time() - start, 2)
    }

    results.append(result)

    print(json.dumps(result, indent=2), flush=True)

    if result["f1"] > max(
        [r["f1"] for r in results[:-1]], default=0
    ):
        import joblib
        joblib.dump(model, MODELS / "extra_trees_advanced_tuned_candidate.joblib")
        print("Saved best candidate.", flush=True)

output = REPORTS / "extratrees_hyperparameter_results.json"
output.write_text(json.dumps(results, indent=2))

print("\nTUNING COMPLETED")
print("Best result:", max(results, key=lambda r: r["f1"]))
print("Report:", output)
