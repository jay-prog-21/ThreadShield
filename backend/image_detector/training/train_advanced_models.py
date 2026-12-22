import gc
import csv
import json
import joblib
import numpy as np
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from advanced_features import extract_advanced_features

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, balanced_accuracy_score
)

DATASET = ROOT / "datasets/lsb_dataset_0.1bpp"
OUTPUT = ROOT / "models"
REPORTS = ROOT / "reports/advanced_training"

OUTPUT.mkdir(exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def load_split(split):
    paths, labels = [], []

    for folder, label in [("normal", 0), ("steganography", 1)]:
        directory = DATASET / split / folder

        if not directory.is_dir():
            raise FileNotFoundError(directory)

        files = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        print(f"{split}/{folder}: {len(files)} images")
        paths.extend(files)
        labels.extend([label] * len(files))

    return paths, np.asarray(labels, dtype=np.int8)


def extract_split(split):
    paths, labels = load_split(split)
    cache_path = REPORTS / f"{split}_431_features.npz"

    if cache_path.exists():
        print(f"\nLoading cached {split} features...")
        data = np.load(cache_path)
        X = data["X"]
        cached_labels = data["y"]

        if X.shape != (len(paths), 431) or not np.array_equal(labels, cached_labels):
            raise RuntimeError(f"Cache mismatch for {split}. Remove {cache_path} and rerun.")

        return X, labels

    print(f"\nExtracting {split} advanced features...")
    rows = []

    for index, path in enumerate(paths, start=1):
        features = extract_advanced_features(path)

        if features.shape != (431,) or not np.isfinite(features).all():
            raise ValueError(f"Invalid features: {path}")

        rows.append(features)

        if index % 250 == 0 or index == len(paths):
            print(f"  {split}: {index}/{len(paths)}")

    X = np.stack(rows).astype(np.float32)
    np.savez_compressed(cache_path, X=X, y=labels)

    print(f"Saved feature cache: {cache_path}")
    return X, labels


print("=" * 70)
print("THREADSHIELD - ADVANCED 431 FEATURE MODEL TRAINING")
print("=" * 70)

# Extract training and validation features.
X_train, y_train = extract_split("train")
X_val, y_val = extract_split("validation")

print("\nTraining matrix:", X_train.shape)
print("Validation matrix:", X_val.shape)

if X_train.shape[1] != 431 or X_val.shape[1] != 431:
    raise RuntimeError("Feature dimension mismatch.")

models = [
    (
        "extra_trees_advanced_v1",
        ExtraTreesClassifier(
            n_estimators=350,
            max_features=0.7,
            min_samples_leaf=2,
            max_depth=40,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        ),
    ),
    (
        "random_forest_advanced_v1",
        RandomForestClassifier(
            n_estimators=300,
            max_features=0.7,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        ),
    ),
]

results = []

for name, model in models:
    print("\n" + "-" * 70)
    print("TRAINING:", name)
    print("-" * 70)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(np.int8)

    result = {
        "model": name,
        "features": 431,
        "training_images": int(len(y_train)),
        "validation_images": int(len(y_val)),
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_val, predictions)),
        "precision": float(precision_score(y_val, predictions, zero_division=0)),
        "recall": float(recall_score(y_val, predictions, zero_division=0)),
        "f1": float(f1_score(y_val, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, predictions)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
    }

    model_path = OUTPUT / f"{name}.joblib"
    joblib.dump(model, model_path, compress=1)

    results.append(result)

    print(json.dumps(result, indent=4))
    print("Saved:", model_path)

    del model
    gc.collect()

# Save validation comparison.
results.sort(key=lambda item: item["roc_auc"], reverse=True)

json_path = REPORTS / "advanced_model_comparison.json"
with open(json_path, "w") as file:
    json.dump(results, file, indent=4)

csv_path = REPORTS / "advanced_model_comparison.csv"
with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 70)
print("ADVANCED MODEL TRAINING COMPLETED")
print("=" * 70)

for result in results:
    print(
        f"{result['model']:<30} "
        f"Accuracy={result['accuracy']:.4f} "
        f"F1={result['f1']:.4f} "
        f"AUC={result['roc_auc']:.4f}"
    )

print("\nReports:", REPORTS)
