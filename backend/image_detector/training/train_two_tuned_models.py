
from pathlib import Path
import gc
import json
import numpy as np
import joblib
import sys

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spatial_features import extract_spatial_features


DATASET = ROOT / "datasets/lsb_dataset_0.1bpp"
MODEL_DIR = ROOT / "models"

SEED = 42
N_JOBS = 2
N_ESTIMATORS = 200


def load_split(split):
    X = []
    y = []

    for class_name, label in [
        ("normal", 0),
        ("steganography", 1)
    ]:
        folder = DATASET / split / class_name
        files = sorted(folder.glob("*.png"))

        if not files:
            raise RuntimeError(f"No images found: {folder}")

        print(f"\nExtracting {split}/{class_name}: {len(files)}")

        for i, path in enumerate(files):
            X.append(extract_spatial_features(path))
            y.append(label)

            if (i + 1) % 1000 == 0:
                print(f"Processed: {i + 1}")

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int8)
    )


EXPERIMENTS = [
    {
        "name": "random_forest_tuned_v2",
        "filename": "lsb_random_forest_tuned_v2.joblib",
        "algorithm": RandomForestClassifier,
        "configs": [
            {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"max_depth": 32, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"max_depth": None, "min_samples_leaf": 2, "max_features": 0.7},
            {"max_depth": 40, "min_samples_leaf": 2, "max_features": 0.7}
        ]
    },
    {
        "name": "extra_trees_tuned_v1",
        "filename": "lsb_extra_trees_tuned_v1.joblib",
        "algorithm": ExtraTreesClassifier,
        "configs": [
            {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"max_depth": 32, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"max_depth": None, "min_samples_leaf": 2, "max_features": 0.7},
            {"max_depth": 40, "min_samples_leaf": 2, "max_features": 0.7}
        ]
    }
]


def train_experiment(experiment, X_train, y_train, X_val, y_val):
    name = experiment["name"]
    model_path = MODEL_DIR / experiment["filename"]
    metadata_path = MODEL_DIR / (name + ".json")

    best_auc = -1
    best_config = None
    best_metrics = None

    print("\n" + "=" * 65)
    print("TUNING:", name)
    print("=" * 65)

    for index, config in enumerate(experiment["configs"], start=1):
        print(f"\nConfiguration {index}/{len(experiment['configs'])}")
        print(config)

        model = experiment["algorithm"](
            n_estimators=N_ESTIMATORS,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=N_JOBS,
            **config
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.50).astype(np.int8)

        auc = roc_auc_score(y_val, probabilities)

        metrics = {
            "accuracy": float(accuracy_score(y_val, predictions)),
            "precision": float(precision_score(
                y_val, predictions, zero_division=0
            )),
            "recall": float(recall_score(
                y_val, predictions, zero_division=0
            )),
            "f1": float(f1_score(
                y_val, predictions, zero_division=0
            )),
            "roc_auc": float(auc)
        }

        print("Accuracy:", round(metrics["accuracy"], 4))
        print("Precision:", round(metrics["precision"], 4))
        print("Recall:", round(metrics["recall"], 4))
        print("F1:", round(metrics["f1"], 4))
        print("ROC-AUC:", round(auc, 4))

        if auc > best_auc:
            best_auc = auc
            best_config = config.copy()
            best_metrics = metrics.copy()

            # Save only the best candidate for this new model.
            joblib.dump(model, model_path)

            with open(metadata_path, "w") as file:
                json.dump({
                    "name": name,
                    "algorithm": experiment["algorithm"].__name__,
                    "features": 218,
                    "best_parameters": best_config,
                    "validation_metrics": best_metrics,
                    "threshold": 0.50,
                    "training_images": len(X_train),
                    "validation_images": len(X_val)
                }, file, indent=4)

            print("NEW BEST MODEL SAVED:", model_path)

        del model, probabilities, predictions
        gc.collect()

    print("\nBEST CONFIGURATION:", name)
    print(best_config)
    print("BEST VALIDATION METRICS:", best_metrics)

    return best_metrics


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    print("\nTHREADSHIELD TWO-MODEL HYPERPARAMETER TUNING")
    print("Workers:", N_JOBS)
    print("Trees per configuration:", N_ESTIMATORS)

    print("\nLoading training data...")
    X_train, y_train = load_split("train")

    print("\nLoading validation data...")
    X_val, y_val = load_split("validation")

    if X_train.shape[1] != 218 or X_val.shape[1] != 218:
        raise ValueError("Spatial feature count mismatch.")

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    results = {}

    try:
        for experiment in EXPERIMENTS:
            results[experiment["name"]] = train_experiment(
                experiment,
                X_train,
                y_train,
                X_val,
                y_val
            )

            gc.collect()

    finally:
        del X_train, X_val, y_train, y_val
        gc.collect()

    print("\n" + "=" * 65)
    print("BOTH MODEL EXPERIMENTS COMPLETE")
    print("=" * 65)

    for name, metrics in results.items():
        print(name, metrics)


if __name__ == "__main__":
    main()

