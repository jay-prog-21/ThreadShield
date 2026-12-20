
from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


MODEL_REGISTRY = {
    "random_forest": {
        "filename": "lsb_random_forest.joblib",
        "algorithm": "RandomForestClassifier",
        "features": 71,
        "purpose": "Legacy LSB detection"
    },
    "random_forest_v2": {
        "filename": "lsb_random_forest_v2.joblib",
        "algorithm": "RandomForestClassifier",
        "features": 203,
        "purpose": "Statistical and pixel-pair detection"
    },
    "random_forest_spatial": {
        "filename": "lsb_random_forest_spatial_v1.joblib",
        "algorithm": "RandomForestClassifier",
        "features": 218,
        "purpose": "Spatial LSB detection"
    },
    "random_forest_tuned_v2": {
        "filename": "lsb_random_forest_tuned_v2.joblib",
        "algorithm": "RandomForestClassifier",
        "features": 218,
        "purpose": "Tuned spatial LSB detection"
    },
    "extra_trees_tuned_v1": {
        "filename": "lsb_extra_trees_tuned_v1.joblib",
        "algorithm": "ExtraTreesClassifier",
        "features": 218,
        "purpose": "Primary tuned spatial LSB detection"
    }
}


class ModelRegistry:

    def __init__(self):
        self.models = MODEL_REGISTRY.copy()

    def get_model_info(self, model_name):
        if model_name not in self.models:
            raise KeyError(f"Unknown model: {model_name}")

        info = self.models[model_name].copy()
        model_path = MODEL_DIR / info["filename"]

        info["available"] = model_path.is_file()
        return info

    def load_model(self, model_name):
        info = self.get_model_info(model_name)

        if not info["available"]:
            raise FileNotFoundError(
                f"Model file missing: {info['filename']}"
            )

        model_path = MODEL_DIR / info["filename"]
        model = joblib.load(model_path)

        actual_features = getattr(model, "n_features_in_", None)

        if actual_features != info["features"]:
            raise ValueError(
                f"{model_name}: expected {info['features']} features, "
                f"but model has {actual_features}"
            )

        return model

    def list_models(self):
        return {
            name: self.get_model_info(name)
            for name in self.models
        }


registry = ModelRegistry()


if __name__ == "__main__":
    print("\nTHREADSHIELD MODEL REGISTRY\n")

    for name, info in registry.list_models().items():
        status = "AVAILABLE" if info["available"] else "MISSING"

        print(
            f"{name:30} "
            f"{info['features']:3} features  {status}"
        )

    print(f"\nTotal registered models: {len(MODEL_REGISTRY)}")
