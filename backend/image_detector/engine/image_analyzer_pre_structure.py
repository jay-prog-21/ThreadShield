from pathlib import Path
from PIL import Image, UnidentifiedImageError
import hashlib
import warnings


SUPPORTED_FORMATS = {
    "PNG", "JPEG", "JPG", "WEBP", "BMP", "GIF", "TIFF"
}


def calculate_sha256(image_path):
    """Calculate the SHA-256 hash of an image file."""

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def analyze_image(image_path):
    """Inspect image properties and return a structured report."""

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if not path.is_file():
        raise ValueError("The supplied path is not a file.")

    file_size = path.stat().st_size

    if file_size == 0:
        raise ValueError("Image file is empty.")

    warnings_found = []

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            # First pass: verify image integrity.
            with Image.open(path) as image:
                image_format = image.format
                image.verify()

            # Second pass: collect image properties.
            with Image.open(path) as image:
                width, height = image.size
                image_mode = image.mode
                frame_count = getattr(image, "n_frames", 1)
                is_animated = getattr(image, "is_animated", False)

                exif = image.getexif()
                exif_tags = [
                    str(tag) for tag in exif.keys()
                ]

                image_info = {
                    "format": image_format,
                    "width": width,
                    "height": height,
                    "mode": image_mode,
                    "frame_count": frame_count,
                    "is_animated": is_animated,
                    "has_exif": bool(exif_tags),
                    "exif_tag_count": len(exif_tags)
                }

    except Image.DecompressionBombWarning:
        raise ValueError(
            "Image dimensions exceed the safe inspection limit."
        )

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Invalid or unreadable image: {error}")

    if image_format is None:
        warnings_found.append("Image format could not be identified.")

    elif image_format.upper() not in SUPPORTED_FORMATS:
        warnings_found.append(
            f"Unusual or unsupported image format: {image_format}"
        )

    extension = path.suffix.lower().lstrip(".")

    expected_extensions = {
        "PNG": {"png"},
        "JPEG": {"jpg", "jpeg"},
        "WEBP": {"webp"},
        "BMP": {"bmp"},
        "GIF": {"gif"},
        "TIFF": {"tif", "tiff"}
    }

    if image_format and extension not in expected_extensions.get(
        image_format.upper(), set()
    ):
        warnings_found.append(
            "File extension does not match detected image format."
        )

    if not image_info["has_exif"]:
        warnings_found.append("No EXIF metadata found.")

    if image_info["is_animated"]:
        warnings_found.append("Animated image detected.")

    report = {
        "success": True,
        "filename": path.name,
        "file_size_bytes": file_size,
        "sha256": calculate_sha256(path),
        "image": image_info,
        "warnings": warnings_found
    }

    return report


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m engine.image_analyzer <image_path>")
        sys.exit(1)

    try:
        result = analyze_image(sys.argv[1])
        print(json.dumps(result, indent=4))

    except (ValueError, FileNotFoundError) as error:
        print(f"Analysis failed: {error}")
        sys.exit(1)
