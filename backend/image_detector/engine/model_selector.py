
"""
ThreadShield Hybrid Model Selector

Selects compatible primary and secondary models.
Does not load models into memory.
"""

from engine.model_registry import registry


# Only verified feature pipelines are enabled initially.

VERIFIED_PIPELINES = {
    "random_forest": {
        "extractor": "legacy",
        "features": 71,
        "formats": {"PNG"},
        "role": "secondary"
    },
    "random_forest_v2": {
        "extractor": "standard",
        "features": 203,
        "formats": {"PNG"},
        "role": "secondary"
    },
    "random_forest_spatial": {
        "extractor": "spatial",
        "features": 218,
        "formats": {"PNG"},
        "role": "secondary"
    },
    "random_forest_tuned_v2": {
        "extractor": "spatial",
        "features": 218,
        "formats": {"PNG"},
        "role": "secondary"
    },
    "extra_trees_tuned_v1": {
        "extractor": "spatial",
        "features": 218,
        "formats": {"PNG"},
        "role": "primary"
    }
}


def select_models(analysis_result):
    """
    Select models using image analysis information.

    Expected input:
        Result returned by analyze_image().
    """

    if not analysis_result.get("success"):
        return {
            "success": False,
            "primary": None,
            "secondary": [],
            "skipped": [],
            "reason": "Image analysis was unsuccessful."
        }

    image_info = analysis_result.get("image", {})

    image_format = str(
        image_info.get("format") or ""
    ).upper()

    width = image_info.get("width", 0)
    height = image_info.get("height", 0)

    if not isinstance(width, int) or not isinstance(height, int):
        return {
            "success": False,
            "primary": None,
            "secondary": [],
            "skipped": [],
            "reason": "Invalid image dimensions."
        }

    if width < 2 or height < 2:
        return {
            "success": False,
            "primary": None,
            "secondary": [],
            "skipped": [],
            "reason": "Image dimensions are too small."
        }

    result = {
        "success": True,
        "image_format": image_format,
        "primary": None,
        "secondary": [],
        "skipped": [],
        "reason": None
    }

    # Evaluate each verified model independently.
    for model_name, pipeline in VERIFIED_PIPELINES.items():

        if image_format not in pipeline["formats"]:
            result["skipped"].append({
                "model": model_name,
                "reason": (
                    f"Not yet validated for {image_format} images."
                )
            })
            continue

        # Spatial extraction requires sufficiently large images.
        if pipeline["extractor"] == "spatial":
            if width < 16 or height < 16:
                result["skipped"].append({
                    "model": model_name,
                    "reason": (
                        "Spatial extraction requires at least "
                        "16x16 pixels."
                    )
                })
                continue

        # Check model availability without loading it.
        try:
            model_info = registry.get_model_info(model_name)
        except KeyError:
            result["skipped"].append({
                "model": model_name,
                "reason": "Model is not registered."
            })
            continue

        if not model_info["available"]:
            result["skipped"].append({
                "model": model_name,
                "reason": "Model file is missing."
            })
            continue

        # Verify registry feature count against pipeline.
        if model_info["features"] != pipeline["features"]:
            result["skipped"].append({
                "model": model_name,
                "reason": "Feature count mismatch."
            })
            continue

        selected = {
            "name": model_name,
            "extractor": pipeline["extractor"],
            "features": pipeline["features"]
        }

        if pipeline["role"] == "primary":
            result["primary"] = selected
        else:
            result["secondary"].append(selected)

    if result["primary"] is None:
        result["reason"] = (
            "No verified primary model is available "
            "for this image format."
        )

    return result


if __name__ == "__main__":
    from pprint import pprint

    sample_image = {
        "success": True,
        "image": {
            "format": "PNG",
            "width": 512,
            "height": 512
        }
    }

    print("\nTHREADSHIELD HYBRID MODEL SELECTION\n")
    pprint(select_models(sample_image))

