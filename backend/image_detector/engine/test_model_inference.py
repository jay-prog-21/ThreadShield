
import gc
import numpy as np
from PIL import Image

from engine.model_registry import registry
from engine.model_selector import select_models
from engine.feature_extractors import (
    extract_legacy_features,
    extract_standard_features,
    extract_spatial_features,
)

IMAGE_PATH = "test_image.png"

EXTRACTORS = {
    "legacy": extract_legacy_features,
    "standard": extract_standard_features,
    "spatial": extract_spatial_features,
}


def main():
    print("\nTHREADSHIELD MODEL INFERENCE TEST")
    print("=" * 55)

    # Inspect image
    with Image.open(IMAGE_PATH) as image:
        image_format = image.format.upper()
        width, height = image.size

    print("Image:", IMAGE_PATH)
    print("Format:", image_format)
    print("Dimensions:", width, "x", height)

    # Ask selector which models are compatible
    analysis_result = {
        "success": True,
        "image": {
            "format": image_format,
            "width": width,
            "height": height,
        },
    }

    selection = select_models(analysis_result)

    if not selection["success"] or selection["primary"] is None:
        print("\nNo compatible primary model.")
        print("Reason:", selection["reason"])
        return

    selected_models = [
        selection["primary"],
        *selection["secondary"],
    ]

    print("\nSelected models:", len(selected_models))
    print("=" * 55)

    # Extract features once per extractor
    feature_cache = {}

    for selected in selected_models:
        extractor_name = selected["extractor"]

        if extractor_name not in feature_cache:
            print("\nExtracting", extractor_name, "features...")

            features = EXTRACTORS[extractor_name](IMAGE_PATH)
            features = np.asarray(features, dtype=np.float32).reshape(1, -1)

            feature_cache[extractor_name] = features

            print("Feature shape:", features.shape)

    # Load, predict and unload each model sequentially
    for selected in selected_models:
        name = selected["name"]
        extractor_name = selected["extractor"]
        expected_features = selected["features"]

        print("\n" + "-" * 55)
        print("MODEL:", name)
        print("ROLE:", "PRIMARY" if name == selection["primary"]["name"]
              else "SECONDARY")

        model = None

        try:
            features = feature_cache[extractor_name]

            if features.shape[1] != expected_features:
                raise ValueError(
                    f"Feature mismatch: expected {expected_features}, "
                    f"received {features.shape[1]}"
                )

            model = registry.load_model(name)

            prediction = int(model.predict(features)[0])

            classes = list(model.classes_)
            positive_index = classes.index(1)
            probabilities = model.predict_proba(features)[0]

            stego_probability = float(probabilities[positive_index])
            normal_probability = 1.0 - stego_probability

            result = (
                "POTENTIAL STEGANOGRAPHY"
                if prediction == 1
                else "NORMAL"
            )

            print("Features:", features.shape[1])
            print("Prediction:", result)
            print(f"Normal probability: {normal_probability:.4f}")
            print(f"Steganography probability: {stego_probability:.4f}")
            print("STATUS: SUCCESS")

        except Exception as error:
            print("STATUS: FAILED")
            print("Error:", str(error))

        finally:
            if model is not None:
                registry.unload_model(name)
                del model

            gc.collect()

    print("\n" + "=" * 55)
    print("INFERENCE TEST COMPLETE")
    print("Loaded models remaining:", len(registry.loaded_models))
    print("=" * 55)


if __name__ == "__main__":
    main()

