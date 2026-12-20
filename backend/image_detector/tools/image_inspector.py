
import hashlib
import json
from pathlib import Path

from PIL import Image, ExifTags, UnidentifiedImageError


MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
    "GIF",
    "BMP",
}


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_image(file_path):
    path = Path(file_path)

    if not path.is_file():
        return {"error": "Image file does not exist."}

    file_size = path.stat().st_size

    if file_size > MAX_FILE_SIZE:
        return {"error": "Image exceeds the 10 MB file-size limit."}

    if file_size == 0:
        return {"error": "Image file is empty."}

    try:
        with Image.open(path) as image:
            actual_format = image.format

            if actual_format not in SUPPORTED_FORMATS:
                return {
                    "error": "Unsupported image format.",
                    "detected_format": actual_format,
                }

            image.verify()

        # Reopen after verify() before reading image properties.
        with Image.open(path) as image:
            width, height = image.size

            exif_data = image.getexif()
            exif_names = {
                ExifTags.TAGS.get(tag, str(tag))
                for tag in exif_data.keys()
            }

            metadata_keys = sorted(str(key) for key in image.info.keys())

            extension = path.suffix.lower()

            expected_extensions = {
                "JPEG": {".jpg", ".jpeg"},
                "PNG": {".png"},
                "WEBP": {".webp"},
                "GIF": {".gif"},
                "BMP": {".bmp"},
            }

            extension_mismatch = (
                extension not in expected_extensions.get(actual_format, set())
            )

            result = {
                "status": "inspected",
                "filename": path.name,
                "file_size_bytes": file_size,
                "sha256": calculate_sha256(path),
                "actual_format": actual_format,
                "extension": extension,
                "extension_mismatch": extension_mismatch,
                "width": width,
                "height": height,
                "image_mode": image.mode,
                "pixel_count": width * height,
                "exif_fields": sorted(exif_names),
                "metadata_keys": metadata_keys,
                "security_note": (
                    "Metadata presence and extension mismatches are "
                    "inspection signals, not proof of malicious content."
                ),
            }

            return result

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as error:
        return {
            "error": "Image validation failed.",
            "details": str(error),
        }


if __name__ == "__main__":
    result = inspect_image("test_image.png")
    print(json.dumps(result, indent=4))
