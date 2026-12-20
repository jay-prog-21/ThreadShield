
from pathlib import Path
from PIL import Image
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

DATASET = Path("datasets/lsb_dataset_0.1bpp")
MODEL_DIR = Path("models")

SEED = 42


def extract_features(image_path):
    """Extract statistical, texture and LSB pixel-pair features."""

    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L"), dtype=np.uint8)

    features = []

    # 1. Basic pixel statistics
    features.extend([
        pixels.mean(),
        pixels.std(),
        np.median(pixels),
        np.percentile(pixels, 25),
        np.percentile(pixels, 75)
    ])

    # 2. Pixel intensity histogram
    histogram, _ = np.histogram(
        pixels, bins=32, range=(0, 256), density=True
    )
    features.extend(histogram)

    # 3. Bit-plane statistics
    for bit in range(8):
        plane = (pixels >> bit) & 1
        features.append(plane.mean())

    # 4. LSB transition statistics
    lsb = pixels & 1

    horizontal = lsb[:, 1:] != lsb[:, :-1]
    vertical = lsb[1:, :] != lsb[:-1, :]

    features.extend([
        horizontal.mean(),
        vertical.mean()
    ])

    # 5. Neighbouring pixel differences
    differences = [
        np.abs(
            pixels[:, 1:].astype(np.int16) -
            pixels[:, :-1].astype(np.int16)
        ),
        np.abs(
            pixels[1:, :].astype(np.int16) -
            pixels[:-1, :].astype(np.int16)
        )
    ]

    for difference in differences:
        features.extend([
            difference.mean(),
            difference.std()
        ])

        diff_hist, _ = np.histogram(
            difference,
            bins=[0, 1, 2, 3, 5, 9, 17, 33, 65, 129, 256],
            density=True
        )
        features.extend(diff_hist)

    # 6. NEW: Adjacent even/odd intensity pair imbalance
    intensity_counts = np.bincount(
        pixels.ravel(),
        minlength=256
    )

    even_counts = intensity_counts[0::2].astype(np.float64)
    odd_counts = intensity_counts[1::2].astype(np.float64)

    pair_imbalance = (
        np.abs(even_counts - odd_counts) /
        (even_counts + odd_counts + 1e-8)
    )

    features.extend(pair_imbalance)

    # 7. NEW: Overall pair-balance statistics
    features.extend([
        pair_imbalance.mean(),
        pair_imbalance.std(),
        np.median(pair_imbalance),
        np.percentile(pair_imbalance, 75)
    ])
    # 8. Local LSB spatial features (8x8 grid)
    grid_size = 8
    height, width = lsb.shape

    block_h = height // grid_size
    block_w = width // grid_size

    local_proportions = []
    local_horizontal = []
    local_vertical = []

    for row in range(grid_size):
        for col in range(grid_size):
            block = lsb[
                row * block_h:(row + 1) * block_h,
                col * block_w:(col + 1) * block_w
            ]

            local_proportions.append(block.mean())
            local_horizontal.append(
                (block[:, 1:] != block[:, :-1]).mean()
            )
            local_vertical.append(
                (block[1:, :] != block[:-1, :]).mean()
            )

    for values in (
        local_proportions,
        local_horizontal,
        local_vertical
    ):
        features.extend([
            np.mean(values),
            np.std(values),
            np.min(values),
            np.max(values),
            np.percentile(values, 25)
        ])

    return np.asarray(features, dtype=np.float32)


def load_split(split_name):
    X = []
    y = []

    classes = [
        ("normal", 0),
        ("steganography", 1)
    ]

    for class_name, label in classes:
        folder = DATASET / split_name / class_name
        files = sorted(folder.glob("*.png"))

        if not files:
            raise RuntimeError(f"No images found in {folder}")

        print(f"Extracting {split_name}/{class_name}: {len(files)} images")

        for index, path in enumerate(files):
            X.append(extract_features(path))
            y.append(label)

            if (index + 1) % 1000 == 0:
                print(f"  Processed {index + 1}/{len(files)}")

    return np.asarray(X), np.asarray(y)


def evaluate(model, X, y, label):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    print(f"\n{label} RESULTS")
    print("Accuracy:", accuracy_score(y, predictions))
    print("ROC-AUC:", roc_auc_score(y, probabilities))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y,
        predictions,
        target_names=["Normal", "Steganography"]
    ))


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading training data...")
    X_train, y_train = load_split("train")

    print("\nLoading validation data...")
    X_val, y_val = load_split("validation")

    print("\nLoading test data...")
    X_test, y_test = load_split("test")

    print("\nFeature shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print("\nTraining upgraded Random Forest...")

    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    evaluate(model, X_val, y_val, "VALIDATION")
    evaluate(model, X_test, y_test, "TEST")

    model_path = MODEL_DIR / "lsb_random_forest_spatial_v1.joblib"
    joblib.dump(model, model_path)

    print("\nUPGRADED TRAINING COMPLETE")
    print("Saved model:", model_path)


if __name__ == "__main__":
    main()
