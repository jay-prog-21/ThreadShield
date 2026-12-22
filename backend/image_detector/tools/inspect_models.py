import gc
import joblib
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "extra_trees_tuned_v1.joblib.gz"
)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Primary model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    try:
        print(f"Inspecting: {MODEL_PATH.name}")
        print("Algorithm:", type(model).__name__)
        print("Feature count:", model.n_features_in_)
        print("Estimators:", len(model.estimators_))
        print("Classes:", model.classes_)
    finally:
        del model
        gc.collect()


if __name__ == "__main__":
    main()
