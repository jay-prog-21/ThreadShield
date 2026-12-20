
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from engine.inference_engine import scan_image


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

SUPPORTED_FORMATS = {
    "PNG",
    "JPEG",
    "WEBP",
    "BMP",
    "TIFF",
    "GIF",
}


@app.get("/")
def home():
    return {
        "success": True,
        "message": "ThreadShield Image Detection API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "service": "ThreadShield Image Detector",
        "status": "running",
        "max_upload_mb": 10,
        "supported_formats": sorted(SUPPORTED_FORMATS),
    }


def prepare_image(contents: bytes) -> tuple[bytes, str]:
    """
    Validate the uploaded image.

    Original PNG bytes are preserved because the existing
    detector may inspect PNG structural anomalies.

    Other supported formats are converted to PNG.
    """

    try:
        with Image.open(BytesIO(contents)) as image:
            image_format = (image.format or "").upper()

            if image_format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format."
                )

            # Verify the image structure.
            image.verify()

        # Reopen after verify().
        with Image.open(BytesIO(contents)) as image:
            image_format = (image.format or "").upper()

            if image_format == "PNG":
                # Preserve original PNG bytes, including
                # possible trailing data and structural anomalies.
                image.load()
                return contents, "PNG"

            # Process only the first frame of animated images.
            if image_format == "GIF":
                image.seek(0)

            image = ImageOps.exif_transpose(image)
            image.load()

            # Normalize formats unsupported by the PNG encoder.
            if image.mode not in ("RGB", "RGBA", "L", "LA"):
                image = image.convert("RGB")

            output = BytesIO()
            image.save(output, format="PNG")

            return output.getvalue(), image_format

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid, corrupted or unreadable image."
        )


@app.post("/api/v1/scan/image")
async def scan_uploaded_image(
    file: UploadFile = File(...)
) -> dict[str, Any]:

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
        processed_image, original_format = await run_in_threadpool(
            prepare_image,
            contents
        )

        with NamedTemporaryFile(
            suffix=".png",
            delete=False
        ) as temp_file:

            temp_file.write(processed_image)
            temp_path = Path(temp_file.name)

        result = await run_in_threadpool(
            scan_image,
            str(temp_path)
        )

        return {
            "success": True,
            "filename": Path(file.filename).name,
            "original_format": original_format,
            "processed_format": "PNG",
            "scan_result": result,
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Image scanning failed. Check the detector logs."
        )

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

        await file.close()
