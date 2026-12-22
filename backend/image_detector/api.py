
import asyncio
from io import BytesIO
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any
import warnings

import joblib
from sklearn.ensemble import ExtraTreesClassifier
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from production_inference import PRIMARY_MODEL_NAME, scan_primary_image


logger = logging.getLogger(__name__)


app = FastAPI(
    title="ThreadShield Image Detection API",
    description="Scans supported images for potential hidden information.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 2_000_000
IMAGE_SCAN_SEMAPHORE = asyncio.Semaphore(1)
EXPECTED_FEATURES = 218
EXPECTED_ESTIMATORS = 200
MODEL_DIR = Path(__file__).resolve().parent / "models"
PRIMARY_MODEL_FILENAME = "extra_trees_tuned_v1.joblib.gz"
PRIMARY_MODEL_PATH = MODEL_DIR / PRIMARY_MODEL_FILENAME
MODEL_FILES = {
    "extra_trees_tuned_v1": PRIMARY_MODEL_FILENAME,
}
_primary_model_lock = Lock()
_primary_model = None
_primary_model_error = None

SUPPORTED_FORMATS = {
    "PNG",
    "JPEG",
    "WEBP",
    "BMP",
    "TIFF",
    "GIF",
}


def load_primary_model():
    """Load and validate the bundled production model exactly once."""
    global _primary_model, _primary_model_error

    with _primary_model_lock:
        if _primary_model is not None:
            return _primary_model

        if _primary_model_error is not None:
            raise RuntimeError(_primary_model_error)

        try:
            if not PRIMARY_MODEL_PATH.is_file():
                raise FileNotFoundError(
                    f"Model file missing: {PRIMARY_MODEL_FILENAME}"
                )

            model = joblib.load(PRIMARY_MODEL_PATH)
            if not isinstance(model, ExtraTreesClassifier):
                raise TypeError(
                    "Expected ExtraTreesClassifier, "
                    f"got {type(model).__name__}."
                )

            actual_features = getattr(model, "n_features_in_", None)
            if actual_features != EXPECTED_FEATURES:
                raise ValueError(
                    f"Expected {EXPECTED_FEATURES} features, "
                    f"but model has {actual_features}."
                )

            actual_estimators = getattr(model, "n_estimators", None)
            if actual_estimators != EXPECTED_ESTIMATORS:
                raise ValueError(
                    f"Expected {EXPECTED_ESTIMATORS} estimators, "
                    f"but model has {actual_estimators}."
                )

            fitted_estimators = len(getattr(model, "estimators_", ()))
            if fitted_estimators != EXPECTED_ESTIMATORS:
                raise ValueError(
                    f"Expected {EXPECTED_ESTIMATORS} fitted estimators, "
                    f"but model has {fitted_estimators}."
                )

        except Exception as exc:
            _primary_model_error = (
                f"Unable to load primary model {PRIMARY_MODEL_NAME}: "
                f"{type(exc).__name__}: {exc}"
            )
            raise RuntimeError(_primary_model_error) from exc

        _primary_model = model
        return _primary_model


def _primary_model_status():
    with _primary_model_lock:
        loaded = _primary_model is not None
        load_error = _primary_model_error

    available = PRIMARY_MODEL_PATH.is_file()
    return {
        "name": PRIMARY_MODEL_NAME,
        "filename": PRIMARY_MODEL_FILENAME,
        "available": available,
        "loaded": loaded,
        "load_error": load_error,
        "ready": available and loaded and load_error is None,
    }


def scan_image(image_path):
    try:
        model = load_primary_model()
    except RuntimeError as exc:
        return scan_primary_image(
            image_path,
            model_error=str(exc),
        )

    return scan_primary_image(image_path, model)


@app.get("/")
def home():
    return {
        "success": True,
        "message": "ThreadShield Image Detection API is running",
        "docs": "/docs",
    }


@app.head("/")
def home_head():
    return Response(status_code=200)


@app.get("/health")
def health():
    model_files = {
        name: (MODEL_DIR / filename).is_file()
        for name, filename in MODEL_FILES.items()
    }
    primary_model = _primary_model_status()
    missing_models = [
        name for name, available in model_files.items() if not available
    ]

    return {
        "success": True,
        "service": "ThreadShield Image Detector",
        "status": "running",
        "model_files_available": primary_model["available"],
        "model_ready": primary_model["ready"],
        "required_missing_models": (
            []
            if primary_model["available"]
            else [PRIMARY_MODEL_NAME]
        ),
        "primary_model": primary_model,
        "model_files": model_files,
        "missing_models": missing_models,
        "max_upload_mb": 10,
        "max_image_pixels": MAX_IMAGE_PIXELS,
        "supported_formats": sorted(SUPPORTED_FORMATS),
    }


@app.get("/ready")
def readiness():
    primary_model = _primary_model_status()
    if (
        primary_model["available"]
        and not primary_model["loaded"]
        and primary_model["load_error"] is None
    ):
        try:
            load_primary_model()
        except RuntimeError as exc:
            logger.error("Primary model readiness check failed: %s", exc)
        primary_model = _primary_model_status()

    body = {
        "success": primary_model["ready"],
        "status": "ready" if primary_model["ready"] else "not_ready",
        "primary_model": primary_model,
    }

    return JSONResponse(
        status_code=200 if primary_model["ready"] else 503,
        content=body,
    )


def prepare_image(contents: bytes) -> tuple[bytes, str, str]:
    """
    Validate the uploaded image.

    Original PNG bytes are preserved because the existing
    detector may inspect PNG structural anomalies.

    Static non-PNG formats are converted to PNG. Animated images retain
    their original bytes so inference can skip unsupported multi-frame ML.
    """

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(BytesIO(contents)) as image:
                image_format = (image.format or "").upper()

                if image_format not in SUPPORTED_FORMATS:
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported image format."
                    )

                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Image exceeds the supported limit of "
                            f"{MAX_IMAGE_PIXELS:,} pixels."
                        ),
                    )

                image.verify()

            with Image.open(BytesIO(contents)) as image:
                image_format = (image.format or "").upper()
                frame_count = getattr(image, "n_frames", 1)

                if image_format == "PNG":
                    image.load()
                    return contents, image_format, image_format

                if frame_count > 1:
                    return contents, image_format, image_format

                image = ImageOps.exif_transpose(image)
                image.load()

                if image.mode not in ("RGB", "RGBA", "L", "LA"):
                    image = image.convert("RGB")

                output = BytesIO()
                image.save(output, format="PNG")

                return output.getvalue(), image_format, "PNG"

    except HTTPException:
        raise

    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise HTTPException(
            status_code=413,
            detail=(
                "Image exceeds the supported limit of "
                f"{MAX_IMAGE_PIXELS:,} pixels."
            )
        )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid, corrupted or unreadable image."
        )


@app.post("/api/v1/scan/image", response_model=None)
async def scan_uploaded_image(
    file: UploadFile = File(...)
) -> dict[str, Any] | JSONResponse:
    async with IMAGE_SCAN_SEMAPHORE:
        return await _scan_uploaded_image(file)


async def _scan_uploaded_image(
    file: UploadFile,
) -> dict[str, Any] | JSONResponse:
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please upload an image."
        )

    contents = await file.read(MAX_UPLOAD_BYTES + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum size is 10 MB."
        )

    temp_path = None

    try:
        processed_image, original_format, processed_format = await run_in_threadpool(
            prepare_image,
            contents
        )

        with NamedTemporaryFile(
            suffix=f".{processed_format.lower()}",
            delete=False
        ) as temp_file:

            temp_file.write(processed_image)
            temp_path = Path(temp_file.name)

        result = await run_in_threadpool(
            scan_image,
            str(temp_path),
        )

        response_body = {
            "success": bool(result.get("success", False)),
            "filename": Path(file.filename).name,
            "original_format": original_format,
            "processed_format": processed_format,
            "scan_result": result,
        }
        if not response_body["success"]:
            return JSONResponse(
                status_code=503,
                content=response_body,
            )

        return response_body

    except HTTPException:
        raise

    except Exception:
        logger.exception("Image scanning failed")
        raise HTTPException(
            status_code=500,
            detail="Image scanning failed. Check the detector logs."
        )

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

        await file.close()
