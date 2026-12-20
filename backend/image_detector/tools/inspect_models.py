import joblib
import gc
from pathlib import Path

for path in sorted(Path("models").glob("*.joblib")):
    print(f"\nInspecting: {path.name}")

    try:
        model = joblib.load(path)
        print("Algorithm:", type(model).__name__)
        print("Feature count:", model.n_features_in_)
        print("Classes:", model.classes_)
        del model
        gc.collect()

    except Exception as error:
        print("Error:", error)

print("\nMODEL INSPECTION COMPLETE")
