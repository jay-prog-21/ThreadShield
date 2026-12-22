import logging
from pathlib import Path

import numpy as np

from image_analyzer import analyze_image
from spatial_features import SPATIAL_FEATURE_COUNT, extract_spatial_features


logger = logging.getLogger(__name__)
PRIMARY_MODEL_NAME = "extra_trees_tuned_v1"


def structural_only_report(
    image_report,
    reason,
    *,
    success=True,
    ml_scan="NOT_PERFORMED",
):
    image_info = image_report.get("image", {})
    png_structure = image_report.get("png_structure")

    warnings = list(image_report.get("warnings", []))
    warnings.append(reason)

    structural_status = (
        png_structure.get("structure_status")
        if png_structure
        else None
    )
    structural_anomaly = structural_status in {"TRAILING_DATA", "INVALID"}

    return {
        "success": success and bool(image_report.get("success", False)),
        "filename": image_report.get("filename"),
        "sha256": image_report.get("sha256"),
        "image": image_info,
        "png_structure": png_structure,
        "structural_analysis": png_structure,
        "structural_anomaly": structural_anomaly,
        "ml_scan": ml_scan,
        "prediction": "SUSPICIOUS" if structural_anomaly else "INCONCLUSIVE",
        "model_used": None,
        "models_used": [],
        "models_total": 0 if ml_scan == "NOT_PERFORMED" else 1,
        "models_successful": 0,
        "models_failed": 0 if ml_scan == "NOT_PERFORMED" else 1,
        "reason": reason,
        "assessment": (
            "STRUCTURAL_ANOMALY_DETECTED"
            if structural_anomaly
            else "STRUCTURAL_ANALYSIS_ONLY"
        ),
        "review_required": True,
        "review_recommended": True,
        "warnings": warnings,
    }


def _failed_primary_report(image_report, structural_anomaly, reason):
    failed_model = {
        "success": False,
        "model": PRIMARY_MODEL_NAME,
        "extractor": "spatial",
        "features": SPATIAL_FEATURE_COUNT,
        "error": reason,
        "role": "PRIMARY",
    }
    warnings = list(image_report.get("warnings", []))
    if structural_anomaly:
        warnings.append(
            "PNG structural anomaly detected. Manual review is recommended."
        )
    warnings.append(
        "The primary model failed. No primary ML assessment is available."
    )

    return {
        "success": False,
        "filename": image_report.get("filename"),
        "sha256": image_report.get("sha256"),
        "image": image_report.get("image", {}),
        "png_structure": image_report.get("png_structure") or {},
        "structural_analysis": image_report.get("png_structure") or {},
        "structural_anomaly": structural_anomaly,
        "ml_scan": "FAILED",
        "primary_model": PRIMARY_MODEL_NAME,
        "prediction": "SUSPICIOUS" if structural_anomaly else "INCONCLUSIVE",
        "model_used": None,
        "models_used": [],
        "models_total": 1,
        "models_successful": 0,
        "models_failed": 1,
        "assessment": (
            "STRUCTURAL_ANOMALY_DETECTED"
            if structural_anomaly
            else "ML_SCAN_FAILED"
        ),
        "review_required": True,
        "review_recommended": True,
        "model_results": [failed_model],
        "failed_models": [failed_model],
        "warnings": list(dict.fromkeys(warnings)),
    }


def scan_primary_image(image_path, model=None, model_error=None):
    """Run structural analysis and the single production model."""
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
    structural_anomaly = png_structure.get("structure_status") in {
        "TRAILING_DATA",
        "INVALID",
    }

    if structural_anomaly:
        warnings.append(
            "PNG structural anomaly detected. "
            "Manual review is recommended."
        )

    if image_info.get("frame_count", 1) > 1:
        return structural_only_report(
            image_report,
            "Multi-frame image detected. ML scanning was skipped "
            "because the current pipeline does not analyze every frame.",
        )

    if model_error is not None:
        return _failed_primary_report(
            image_report,
            structural_anomaly,
            model_error,
        )

    if model is None:
        return _failed_primary_report(
            image_report,
            structural_anomaly,
            "Primary model is not available.",
        )

    try:
        extracted = extract_spatial_features(path)
        features = np.asarray(extracted, dtype=np.float32).reshape(1, -1)

        if features.shape[1] != SPATIAL_FEATURE_COUNT:
            raise ValueError(
                f"Feature count mismatch for {PRIMARY_MODEL_NAME}: "
                f"expected {SPATIAL_FEATURE_COUNT}, got {features.shape[1]}."
            )

        if not np.isfinite(features).all():
            raise ValueError("Feature extraction produced non-finite values.")

        model_features = getattr(model, "n_features_in_", None)
        if model_features != SPATIAL_FEATURE_COUNT:
            raise ValueError(
                f"Loaded model expects {model_features} features, "
                f"but pipeline provides {SPATIAL_FEATURE_COUNT}."
            )

        classes = list(model.classes_)
        if 0 not in classes or 1 not in classes:
            raise ValueError(
                f"Model {PRIMARY_MODEL_NAME} must contain both class labels "
                f"0 and 1. Found: {classes}"
            )

        prediction = int(model.predict(features)[0])
        if prediction not in classes:
            raise ValueError(f"Model returned unknown class: {prediction}.")

        probabilities = np.asarray(
            model.predict_proba(features)[0],
            dtype=np.float64,
        )
        if len(probabilities) != len(classes):
            raise ValueError("Probability count does not match model classes.")
        if not np.isfinite(probabilities).all():
            raise ValueError("Model returned non-finite probabilities.")
        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("Model returned probabilities outside [0, 1].")

        probability_sum = float(np.sum(probabilities))
        if not np.isclose(probability_sum, 1.0, atol=1e-5):
            raise ValueError(
                f"Model probabilities do not sum to 1: {probability_sum}."
            )

        stego_probability = float(probabilities[classes.index(1)])
        normal_probability = float(probabilities[classes.index(0)])
    except Exception as exc:
        logger.exception("Primary image inference failed")
        return _failed_primary_report(
            image_report,
            structural_anomaly,
            f"{type(exc).__name__}: {exc}",
        )

    label = "POTENTIAL_STEGANOGRAPHY" if prediction == 1 else "NORMAL"
    model_result = {
        "success": True,
        "model": PRIMARY_MODEL_NAME,
        "extractor": "spatial",
        "features": SPATIAL_FEATURE_COUNT,
        "prediction": prediction,
        "label": label,
        "steganography_probability": stego_probability,
        "normal_probability": normal_probability,
        "role": "PRIMARY",
    }

    assessment = (
        "POTENTIAL_STEGANOGRAPHY"
        if prediction == 1
        else "NO_STEGANOGRAPHY_DETECTED_BY_MODELS"
    )
    if structural_anomaly:
        assessment = "STRUCTURAL_ANOMALY_DETECTED"

    review_recommended = prediction == 1 or structural_anomaly
    if prediction == 0:
        warnings.append(
            "A NORMAL prediction does not prove that the image is safe. "
            "The models were evaluated on a specific LSB steganography "
            "dataset and may not detect other hidden-data techniques."
        )

    final_prediction = (
        "SUSPICIOUS"
        if structural_anomaly
        else (
            "STEGANOGRAPHY_DETECTED"
            if prediction == 1
            else "NORMAL"
        )
    )

    return {
        "success": True,
        "filename": image_report.get("filename"),
        "sha256": image_report.get("sha256"),
        "image": image_info,
        "png_structure": png_structure,
        "structural_analysis": png_structure,
        "structural_anomaly": structural_anomaly,
        "ml_scan": "COMPLETE",
        "primary_model": PRIMARY_MODEL_NAME,
        "model_used": PRIMARY_MODEL_NAME,
        "models_used": [PRIMARY_MODEL_NAME],
        "prediction": final_prediction,
        "primary_prediction": label,
        "stego_probability": stego_probability,
        "primary_steganography_probability": stego_probability,
        "assessment": assessment,
        "agreement_status": "SINGLE_MODEL",
        "models_total": 1,
        "models_successful": 1,
        "models_failed": 0,
        "models_agreeing_with_primary": 1,
        "models_disagreeing_with_primary": 0,
        "agreeing_models": [],
        "disagreeing_models": [],
        "failed_models": [],
        "secondary_models_successful": 0,
        "review_required": review_recommended,
        "review_recommended": review_recommended,
        "model_results": [model_result],
        "warnings": list(dict.fromkeys(warnings)),
    }
