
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
    """Extract statistical and pixel-level features from a grayscale image."""

    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L"), dtype=np.uint8)

    features = []

    # Basic pixel statistics.
    features.extend([
        pixels.mean(),
        pixels.std(),
        np.median(pixels),
        np.percentile(pixels, 25),
        np.percentile(pixels, 75)
    ])

    # Pixel intensity histogram.
    histogram, _ = np.histogram(
        pixels, bins=32, range=(0, 256), density=True
    )
    features.extend(histogram)

    # Bit-plane statistics.
    for bit in range(8):
        plane = (pixels >> bit) & 1
        features.append(plane.mean())

    # LSB transition statistics.
    lsb = pixels & 1

    horizontal = lsb[:, 1:] != lsb[:, :-1]
    vertical = lsb[1:, :] != lsb[:-1, :]

    features.extend([
        horizontal.mean(),
        vertical.mean()
    ])

    # Neighboring pixel differences.
    for difference in [
        np.abs(
            pixels[:, 1:].astype(np.int16) -
            pixels[:, :-1].astype(np.int16)
        ),
        np.abs(
            pixels[1:, :].astype(np.int16) -
            pixels[:-1, :].astype(np.int16)
        )
    ]:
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

    return np.asarray(features, dtype=np.float32)


def load_split(split_name):
    """Load image features and labels for one dataset split."""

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

    print("\nTraining Random Forest classifier...")

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Validation evaluation.
    val_predictions = model.predict(X_val)

    print("\nVALIDATION RESULTS")
    print("Accuracy:", accuracy_score(y_val, val_predictions))
    print(classification_report(
        y_val,
        val_predictions,
        target_names=["Normal", "Steganography"]
    ))

    # Final evaluation on the untouched test split.
    test_predictions = model.predict(X_test)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    print("\nFINAL TEST RESULTS")
    print("Accuracy:", accuracy_score(y_test, test_predictions))
    print("ROC-AUC:", roc_auc_score(y_test, test_probabilities))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        target_names=["Normal", "Steganography"]
    ))

    # Save trained model.
    model_path = MODEL_DIR / "lsb_random_forest.joblib"
    joblib.dump(model, model_path)

    print("\nTRAINING COMPLETE")
    print("Saved model:", model_path)


if __name__ == "__main__":
    main()

