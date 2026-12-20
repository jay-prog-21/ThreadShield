import gc
import csv
import json
import joblib
import numpy as np

from pathlib import Path
from engine.feature_extractors import (
    extract_legacy_features,
    extract_standard_features,
    extract_spatial_features,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent
TEST_DIR = ROOT / "datasets/lsb_dataset_0.1bpp/test"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "reports/independent_test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTRACTORS = {
    "legacy": extract_legacy_features,
    "standard": extract_standard_features,
    "spatial": extract_spatial_features,
}

MODELS = [
    {
        "name": "random_forest",
        "file": "lsb_random_forest.joblib",
        "extractor": "legacy",
        "features": 71,
    },
    {
        "name": "random_forest_v2",
        "file": "lsb_random_forest_v2.joblib",
        "extractor": "standard",
        "features": 203,
    },
    {
        "name": "random_forest_spatial",
        "file": "lsb_random_forest_spatial_v1.joblib",
        "extractor": "spatial",
        "features": 218,
    },
    {
        "name": "random_forest_tuned_v2",
        "file": "lsb_random_forest_tuned_v2.joblib",
        "extractor": "spatial",
        "features": 218,
    },
    {
        "name": "extra_trees_tuned_v1",
        "file": "lsb_extra_trees_tuned_v1.joblib",
        "extractor": "spatial",
        "features": 218,
    },
]

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

print("\n" + "=" * 65)
print("THREADSHIELD - INDEPENDENT TEST EVALUATION")
print("=" * 65)

# Step 1: Load and verify untouched test dataset.
samples = []
labels = []

for folder, label in [("normal", 0), ("steganography", 1)]:
    folder_path = TEST_DIR / folder

    if not folder_path.is_dir():
        raise FileNotFoundError(folder_path)

    files = sorted(
        p for p in folder_path.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    print(f"{folder}: {len(files)} images")

    if len(files) != 1500:
        raise RuntimeError(
            f"Expected 1500 images in {folder}, found {len(files)}. "
            "Evaluation stopped."
        )

    samples.extend(files)
    labels.extend([label] * len(files))

y_true = np.asarray(labels, dtype=np.int8)

print(f"\nTotal test images: {len(samples)}")

if len(samples) != 3000:
    raise RuntimeError("Test dataset must contain exactly 3000 images.")

# Step 2: Extract each feature pipeline only once.
feature_cache = {}

for extractor_name, extractor in EXTRACTORS.items():

    required = {
        model["extractor"]
        for model in MODELS
    }

    if extractor_name not in required:
        continue

    print(f"\nExtracting {extractor_name} features...")

    matrix = []

    for index, image_path in enumerate(samples, start=1):
        features = np.asarray(
            extractor(image_path),
            dtype=np.float32
        )

        if not np.isfinite(features).all():
            raise ValueError(f"Invalid features: {image_path}")

        matrix.append(features)

        if index % 250 == 0:
            print(f"  Processed {index}/3000")

    matrix = np.stack(matrix)

    feature_cache[extractor_name] = matrix

    print(
        f"  Complete: {matrix.shape[0]} images, "
        f"{matrix.shape[1]} features"
    )

# Step 3: Evaluate models sequentially.
all_results = []

for config in MODELS:

    name = config["name"]
    model_path = MODEL_DIR / config["file"]
    extractor_name = config["extractor"]

    print("\n" + "-" * 65)
    print(f"EVALUATING: {name}")
    print("-" * 65)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    X_test = feature_cache[extractor_name]

    if X_test.shape != (3000, config["features"]):
        raise ValueError(
            f"Feature mismatch for {name}: {X_test.shape}"
        )

    model = joblib.load(model_path)

    try:
        if getattr(model, "n_features_in_", None) != config["features"]:
            raise ValueError(f"Model feature mismatch: {name}")

        classes = list(model.classes_)

        if 0 not in classes or 1 not in classes:
            raise ValueError(f"Invalid classes in {name}: {classes}")

        predictions = model.predict(X_test).astype(np.int8)

        probabilities = model.predict_proba(X_test)

        positive_index = classes.index(1)
        stego_probabilities = probabilities[:, positive_index]

        if not np.isfinite(stego_probabilities).all():
            raise ValueError(f"Invalid probabilities from {name}")

        if np.any(predictions < 0) or np.any(predictions > 1):
            raise ValueError(f"Invalid predictions from {name}")

        accuracy = accuracy_score(y_true, predictions)
        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )
        auc = roc_auc_score(y_true, stego_probabilities)

        cm = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        )

        result = {
            "model": name,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(auc),
            "true_negative": int(cm[0, 0]),
            "false_positive": int(cm[0, 1]),
            "false_negative": int(cm[1, 0]),
            "true_positive": int(cm[1, 1]),
            "test_images": 3000,
        }

        all_results.append(result)

        # Save individual confusion matrix.
        cm_path = OUTPUT_DIR / f"{name}_confusion_matrix.csv"

        with open(cm_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Actual/Predicted", "Normal", "Steganography"])
            writer.writerow(["Normal", int(cm[0, 0]), int(cm[0, 1])])
            writer.writerow(["Steganography", int(cm[1, 0]), int(cm[1, 1])])

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print(f"ROC-AUC:   {auc:.4f}")
        print("\nConfusion Matrix:")
        print(cm)

    finally:
        del model
        gc.collect()

# Step 4: Save final comparison.
all_results.sort(
    key=lambda result: result["roc_auc"],
    reverse=True
)

csv_path = OUTPUT_DIR / "model_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(all_results[0].keys())
    )
    writer.writeheader()
    writer.writerows(all_results)

json_path = OUTPUT_DIR / "model_comparison.json"

with open(json_path, "w") as file:
    json.dump(all_results, file, indent=4)

print("\n" + "=" * 80)
print("FINAL INDEPENDENT TEST LEADERBOARD")
print("=" * 80)

print(
    f"{'Model':<30} {'Accuracy':>10} "
    f"{'Precision':>10} {'Recall':>10} "
    f"{'F1':>10} {'AUC':>10}"
)

for result in all_results:
    print(
        f"{result['model']:<30} "
        f"{result['accuracy']:>10.4f} "
        f"{result['precision']:>10.4f} "
        f"{result['recall']:>10.4f} "
        f"{result['f1']:>10.4f} "
        f"{result['roc_auc']:>10.4f}"
    )

print("\nReports saved in:", OUTPUT_DIR)
print("Evaluation completed successfully.")
