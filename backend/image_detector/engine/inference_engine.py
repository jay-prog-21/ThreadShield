
import gc
import json
import sys
from pathlib import Path

import numpy as np

from engine.image_analyzer import analyze_image
from engine.feature_extractors import (
    extract_legacy_features,
    extract_standard_features,
    extract_spatial_features,
)
from engine.model_registry import registry
from engine.model_selector import select_models


EXTRACTORS = {
    "legacy": extract_legacy_features,
    "standard": extract_standard_features,
    "spatial": extract_spatial_features,
}


def predict_with_model(selected, image_path, feature_cache):
    """Run one selected model safely and release it afterward."""

    name = selected["name"]
    extractor_name = selected["extractor"]
    expected_features = selected["features"]

    model = None

    try:
        if extractor_name not in EXTRACTORS:
            raise ValueError(
                f"Unknown feature extractor: {extractor_name}"
            )

        if extractor_name not in feature_cache:
            extractor = EXTRACTORS[extractor_name]
            extracted = extractor(image_path)

            features = np.asarray(
                extracted,
                dtype=np.float32
            ).reshape(1, -1)

            if not np.isfinite(features).all():
                raise ValueError(
                    "Feature extraction produced non-finite values."
                )

            feature_cache[extractor_name] = features

        features = feature_cache[extractor_name]

        if features.shape[1] != expected_features:
            raise ValueError(
                f"Feature count mismatch for {name}: "
                f"expected {expected_features}, "
                f"got {features.shape[1]}."
            )

        model = registry.load_model(name)

        model_features = getattr(
            model,
            "n_features_in_",
            None
        )

        if model_features != expected_features:
            raise ValueError(
                f"Loaded model expects {model_features} features, "
                f"but pipeline provides {expected_features}."
            )

        classes = list(model.classes_)

        if 0 not in classes or 1 not in classes:
            raise ValueError(
                f"Model {name} must contain both class labels 0 and 1. "
                f"Found: {classes}"
            )

        prediction = int(model.predict(features)[0])

        if prediction not in classes:
            raise ValueError(
                f"Model {name} returned unknown class: {prediction}."
            )

        probabilities = np.asarray(
            model.predict_proba(features)[0],
            dtype=np.float64,
        )

        if len(probabilities) != len(classes):
            raise ValueError(
                "Probability count does not match model classes."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Model returned non-finite probabilities."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError(
                "Model returned probabilities outside [0, 1]."
            )

        probability_sum = float(np.sum(probabilities))

        if not np.isclose(probability_sum, 1.0, atol=1e-5):
            raise ValueError(
                f"Model probabilities do not sum to 1: "
                f"{probability_sum}."
            )

        stego_index = classes.index(1)
        normal_index = classes.index(0)

        stego_probability = float(probabilities[stego_index])
        normal_probability = float(probabilities[normal_index])

        label = (
            "POTENTIAL_STEGANOGRAPHY"
            if prediction == 1
            else "NORMAL"
        )

        return {
            "success": True,
            "model": name,
            "extractor": extractor_name,
            "features": expected_features,
            "prediction": prediction,
            "label": label,
            "steganography_probability": stego_probability,
            "normal_probability": normal_probability,
        }

    except Exception as exc:
        return {
            "success": False,
            "model": name,
            "extractor": extractor_name,
            "features": expected_features,
            "error": f"{type(exc).__name__}: {exc}",
        }

    finally:
        # Release the locally loaded model.
        model = None
        gc.collect()


def structural_only_report(image_report, reason):
    """Return structural analysis when ML scanning cannot run."""

    image_info = image_report.get("image", {})
    png_structure = image_report.get("png_structure")

    warnings = list(image_report.get("warnings", []))
    warnings.append(reason)

    structural_status = (
        png_structure.get("structure_status")
        if png_structure
        else None
    )

    structural_anomaly = structural_status in {
        "TRAILING_DATA",
        "INVALID",
    }

    assessment = (
        "STRUCTURAL_ANOMALY_DETECTED"
        if structural_anomaly
        else "STRUCTURAL_ANALYSIS_ONLY"
    )

    return {
        "success": bool(image_report.get("success", False)),
        "filename": image_report.get("filename"),
        "sha256": image_report.get("sha256"),
        "image": image_info,
        "png_structure": png_structure,
        "structural_anomaly": structural_anomaly,
        "ml_scan": "NOT_PERFORMED",
        "reason": reason,
        "assessment": assessment,
        "review_recommended": True,
        "warnings": warnings,
    }


def scan_image(image_path):
    """Analyze an image and run the verified hybrid ML pipeline."""

    path = Path(image_path)

    image_report = analyze_image(path)

    if not image_report.get("success"):
        return {
            "success": False,
            "filename": path.name,
            "ml_scan": "NOT_PERFORMED",
            "reason": "Image analysis failed.",
            "image_analysis": image_report,
        }

    image_info = image_report.get("image", {})
    warnings = list(image_report.get("warnings", []))

    png_structure = image_report.get("png_structure") or {}

    structural_status = png_structure.get("structure_status")

    structural_anomaly = structural_status in {
        "TRAILING_DATA",
        "INVALID",
    }

    if structural_anomaly:
        warnings.append(
            "PNG structural anomaly detected. "
            "Manual review is recommended."
        )

    # Multi-frame images are not silently reduced to their first frame.
    if image_info.get("frame_count", 1) > 1:
        return structural_only_report(
            image_report,
            "Multi-frame image detected. ML scanning was skipped "
            "because the current pipeline does not analyze every frame.",
        )

    # Select only verified model pipelines.
    selection = select_models({
        "success": True,
        "image": image_info,
    })

    if not selection.get("success") or not selection.get("primary"):

        reason = selection.get(
            "reason",
            "No verified ML model pipeline is available for this image.",
        )

        report = structural_only_report(
            image_report,
            reason
        )

        report["skipped_models"] = selection.get("skipped", [])

        return report

    selected_models = [
        selection["primary"],
        *selection.get("secondary", []),
    ]

    feature_cache = {}
    model_results = []

    try:
        for index, selected in enumerate(selected_models):

            result = predict_with_model(
                selected,
                path,
                feature_cache,
            )

            result["role"] = (
                "PRIMARY" if index == 0 else "SECONDARY"
            )

            model_results.append(result)

    finally:
        feature_cache.clear()
        gc.collect()

    successful = [
        result
        for result in model_results
        if result.get("success")
    ]

    failed = [
        result
        for result in model_results
        if not result.get("success")
    ]

    primary_result = model_results[0]

    if not primary_result.get("success"):

        warnings.append(
            "The primary model failed. "
            "No primary ML assessment is available."
        )

        return {
            "success": False,
            "filename": image_report.get("filename"),
            "sha256": image_report.get("sha256"),
            "image": image_info,
            "png_structure": png_structure,
            "structural_anomaly": structural_anomaly,
            "ml_scan": "FAILED",
            "primary_model": primary_result.get("model"),
            "assessment": (
                "STRUCTURAL_ANOMALY_DETECTED"
                if structural_anomaly
                else "ML_SCAN_FAILED"
            ),
            "review_recommended": True,
            "model_results": model_results,
            "failed_models": failed,
            "warnings": warnings,
        }

    primary_prediction = primary_result["prediction"]

    secondary_successful = [
        result
        for result in successful
        if result.get("role") == "SECONDARY"
    ]

    agreeing = [
        result
        for result in secondary_successful
        if result["prediction"] == primary_prediction
    ]

    disagreeing = [
        result
        for result in secondary_successful
        if result["prediction"] != primary_prediction
    ]

    # Unanimous only when every selected model succeeds and agrees.
    unanimous = (
        len(successful) == len(selected_models)
        and len(successful) > 0
        and all(
            result["prediction"] == primary_prediction
            for result in successful
        )
    )

    if unanimous:
        agreement_status = "UNANIMOUS"

        assessment = (
            "POTENTIAL_STEGANOGRAPHY"
            if primary_prediction == 1
            else "NO_STEGANOGRAPHY_DETECTED_BY_MODELS"
        )

    else:
        agreement_status = "MIXED_OR_INCOMPLETE"
        assessment = "INCONCLUSIVE"

    # Structural inspection is independent of ML consensus.
    if structural_anomaly:
        assessment = "STRUCTURAL_ANOMALY_DETECTED"

    review_recommended = (
        primary_prediction == 1
        or not unanimous
        or structural_anomaly
    )

    if primary_prediction == 0:
        warnings.append(
            "A NORMAL prediction does not prove that the image is safe. "
            "The models were evaluated on a specific LSB steganography "
            "dataset and may not detect other hidden-data techniques."
        )

    if failed:
        warnings.append(
            "One or more selected models failed. "
            "The result is incomplete."
        )

    from engine.ai_explainer import explain_scan_result

    ai_explanation = explain_scan_result({
        "filename": image_report.get("filename"),
        "assessment": assessment,
        "primary_model": primary_result.get("model"),
        "primary_prediction": primary_result.get("label"),
        "primary_steganography_probability": (
            primary_result.get("steganography_probability")
        ),
        "agreement_status": agreement_status,
        "models_total": len(selected_models),
        "models_successful": len(successful),
        "models_failed": len(failed),
        "models_agreeing_with_primary": len(agreeing) + 1,
        "models_disagreeing_with_primary": len(disagreeing),
        "review_recommended": review_recommended,
        "structural_anomaly": structural_anomaly,
        "model_results": [
            {
                "model": item.get("model"),
                "prediction": item.get("label"),
                "steganography_probability": (
                    item.get("steganography_probability")
                ),
                "role": item.get("role")
            }
            for item in model_results
        ],
        "warnings": warnings
    })

    return {
        "success": True,
        "filename": image_report.get("filename"),
        "sha256": image_report.get("sha256"),
        "image": image_info,
        "png_structure": png_structure,
        "structural_anomaly": structural_anomaly,
        "ml_scan": "COMPLETE" if not failed else "PARTIAL",
        "primary_model": primary_result["model"],
        "primary_prediction": primary_result["label"],
        "primary_steganography_probability": (
            primary_result["steganography_probability"]
        ),
        "assessment": assessment,
        "agreement_status": agreement_status,
        "models_total": len(selected_models),
        "models_successful": len(successful),
        "models_failed": len(failed),
        "models_agreeing_with_primary": len(agreeing) + 1,
        "models_disagreeing_with_primary": len(disagreeing),
        "agreeing_models": agreeing,
        "disagreeing_models": disagreeing,
        "failed_models": failed,
        "secondary_models_successful": len(secondary_successful),
        "review_recommended": review_recommended,
        "model_results": model_results,
        "ai_explanation": ai_explanation,
        "warnings": warnings,
    }


def main():

    if len(sys.argv) != 2:
        print(
            "Usage: python -m engine.inference_engine <image_path>",
            file=sys.stderr,
        )
        return 2

    image_path = Path(sys.argv[1])

    try:
        report = scan_image(image_path)

        print(
            json.dumps(
                report,
                indent=4,
                default=str
            )
        )

        return 0 if report.get("success") else 1

    except (ValueError, FileNotFoundError) as exc:

        print(
            json.dumps({
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }, indent=4),
            file=sys.stderr,
        )

        return 1

    except Exception as exc:

        print(
            json.dumps({
                "success": False,
                "error": (
                    f"Unexpected {type(exc).__name__}: {exc}"
                ),
            }, indent=4),
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
