import zlib
import re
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



def inspect_png_structure(image_path):
    """Perform PNG chunk, CRC, ordering and metadata inspection."""

    path = Path(image_path)

    result = {
        "checked": True,
        "valid_signature": False,
        "chunk_count": 0,
        "chunks": [],
        "iend_found": False,
        "iend_offset": None,
        "trailing_data_bytes": 0,
        "trailing_data_hex_preview": None,
        "crc_errors": [],
        "structural_errors": [],
        "unknown_chunks": [],
        "metadata": [],
        "suspicious_indicators": [],
        "structure_status": "INVALID",
        "warnings": [],
    }

    file_size = path.stat().st_size

    suspicious_patterns = {
        "URL": rb"https?://[^\s\x00]+",
        "SCRIPT": rb"<script\b",
        "HTML_TAG": rb"<(?:html|iframe|object)\b",
        "BASE64_LIKE": rb"[A-Za-z0-9+/]{128,}={0,2}",
        "SUSPICIOUS_COMMAND": rb"(?:powershell|cmd\.exe|/bin/sh)",
    }

    def inspect_metadata(chunk_type, data):
        """Inspect PNG text metadata without executing its contents."""

        try:
            if chunk_type == b"tEXt":
                parts = data.split(b"\x00", 1)
                if len(parts) != 2:
                    return

                keyword, text = parts
                decoded = text.decode("latin-1", errors="replace")

            elif chunk_type == b"zTXt":
                parts = data.split(b"\x00", 1)
                if len(parts) != 2 or len(parts[1]) < 2:
                    return

                keyword = parts[0]

                if parts[1][0] != 0:
                    result["warnings"].append(
                        "Unsupported zTXt compression method."
                    )
                    return

                decompressor = zlib.decompressobj()
                text_bytes = decompressor.decompress(
                    parts[1][1:], 65537
                )

                if len(text_bytes) > 65536:
                    result["warnings"].append(
                        "zTXt metadata exceeded inspection limit."
                    )
                    return

                decoded = text_bytes.decode(
                    "utf-8", errors="replace"
                )

            elif chunk_type == b"iTXt":
                parts = data.split(b"\x00", 1)

                if len(parts) != 2:
                    return

                keyword, remaining = parts
                if len(remaining) < 2:
                    return

                compressed = remaining[0]
                method = remaining[1]
                remaining = remaining[2:]

                fields = remaining.split(b"\x00", 2)

                if len(fields) != 3:
                    return

                language, translated, text_bytes = fields

                if compressed:
                    if method != 0:
                        return

                    decompressor = zlib.decompressobj()
                    text_bytes = decompressor.decompress(
                        text_bytes, 65537
                    )

                    if len(text_bytes) > 65536:
                        result["warnings"].append(
                            "iTXt metadata exceeded inspection limit."
                        )
                        return

                decoded = text_bytes.decode(
                    "utf-8", errors="replace"
                )

            else:
                return

            result["metadata"].append({
                "chunk": chunk_type.decode("ascii"),
                "keyword": keyword.decode(
                    "latin-1", errors="replace"
                )[:80],
                "text_length": len(decoded),
            })

            raw_text = decoded.encode("utf-8")

            for indicator, pattern in suspicious_patterns.items():
                if re.search(pattern, raw_text, re.IGNORECASE):
                    result["suspicious_indicators"].append({
                        "chunk": chunk_type.decode("ascii"),
                        "indicator": indicator,
                    })

        except (ValueError, zlib.error, UnicodeError):
            result["warnings"].append(
                f"Could not fully inspect {chunk_type.decode('ascii')} metadata."
            )

    with open(path, "rb") as file:

        signature = file.read(8)

        if signature != b"\x89PNG\r\n\x1a\n":
            result["warnings"].append("Invalid PNG signature.")
            result["structural_errors"].append(
                "INVALID_SIGNATURE"
            )
            return result

        result["valid_signature"] = True

        offset = 8
        seen = set()
        previous_type = None
        idat_finished = False

        while offset < file_size:

            file.seek(offset)
            header = file.read(8)

            if len(header) != 8:
                result["structural_errors"].append(
                    "INCOMPLETE_CHUNK_HEADER"
                )
                break

            length = int.from_bytes(header[:4], "big")
            chunk_type = header[4:8]

            if not all(
                (65 <= byte <= 90) or (97 <= byte <= 122)
                for byte in chunk_type
            ):
                result["structural_errors"].append(
                    "INVALID_CHUNK_TYPE"
                )
                break

            chunk_end = offset + 12 + length

            if chunk_end > file_size:
                result["structural_errors"].append(
                    "CHUNK_EXCEEDS_FILE_SIZE"
                )
                break

            result["chunk_count"] += 1

            name = chunk_type.decode("ascii")

            chunk_info = {
                "type": name,
                "length": length,
                "offset": offset,
            }

            result["chunks"].append(chunk_info)

            if chunk_type not in {
                b"IHDR", b"PLTE", b"IDAT", b"IEND",
                b"tRNS", b"cHRM", b"gAMA", b"iCCP",
                b"sBIT", b"sRGB", b"bKGD", b"hIST",
                b"pHYs", b"sPLT", b"tIME",
                b"tEXt", b"zTXt", b"iTXt",
            }:
                result["unknown_chunks"].append(name)

            if chunk_type in seen and chunk_type in {
                b"IHDR", b"PLTE", b"IEND",
            }:
                result["structural_errors"].append(
                    f"DUPLICATE_{name}"
                )

            seen.add(chunk_type)

            if result["chunk_count"] == 1 and chunk_type != b"IHDR":
                result["structural_errors"].append(
                    "IHDR_NOT_FIRST"
                )

            if chunk_type == b"IHDR" and length != 13:
                result["structural_errors"].append(
                    "INVALID_IHDR_LENGTH"
                )

            if chunk_type == b"IDAT":
                if idat_finished:
                    result["structural_errors"].append(
                        "NONCONSECUTIVE_IDAT"
                    )

            elif b"IDAT" in seen:
                idat_finished = True

            if chunk_type == b"PLTE":
                if b"IDAT" in seen:
                    result["structural_errors"].append(
                        "PLTE_AFTER_IDAT"
                    )

            if chunk_type in {b"tEXt", b"zTXt", b"iTXt"}:
                if length <= 1024 * 1024:
                    file.seek(offset + 8)
                    metadata_data = file.read(length)
                    inspect_metadata(chunk_type, metadata_data)
                else:
                    result["warnings"].append(
                        f"{name} metadata exceeds inspection limit."
                    )

            # Verify CRC without loading the entire chunk into memory.
            file.seek(offset + 8)

            crc = zlib.crc32(chunk_type)
            remaining = length

            while remaining:
                block = file.read(min(1024 * 1024, remaining))

                if not block:
                    break

                crc = zlib.crc32(block, crc)
                remaining -= len(block)

            stored_crc_bytes = file.read(4)

            if remaining or len(stored_crc_bytes) != 4:
                result["structural_errors"].append(
                    "INCOMPLETE_CHUNK_DATA"
                )
                break

            stored_crc = int.from_bytes(
                stored_crc_bytes, "big"
            )

            if (crc & 0xffffffff) != stored_crc:
                result["crc_errors"].append(name)

            if chunk_type == b"IEND":

                if length != 0:
                    result["structural_errors"].append(
                        "INVALID_IEND_LENGTH"
                    )

                result["iend_found"] = True
                result["iend_offset"] = offset

                result["trailing_data_bytes"] = (
                    file_size - chunk_end
                )

                if result["trailing_data_bytes"] > 0:
                    file.seek(chunk_end)
                    result["trailing_data_hex_preview"] = (
                        file.read(64).hex()
                    )

                offset = chunk_end
                break

            previous_type = chunk_type
            offset = chunk_end

        if not result["iend_found"]:
            result["structural_errors"].append(
                "MISSING_IEND"
            )

        if b"IHDR" not in seen:
            result["structural_errors"].append(
                "MISSING_IHDR"
            )

        if b"IDAT" not in seen:
            result["structural_errors"].append(
                "MISSING_IDAT"
            )

        if result["trailing_data_bytes"] > 0:
            result["warnings"].append(
                "Data found after PNG IEND chunk."
            )

        if result["crc_errors"]:
            result["warnings"].append(
                "One or more PNG chunk CRC checks failed."
            )

        if result["unknown_chunks"]:
            result["warnings"].append(
                "Unknown PNG chunks require review."
            )

        if result["suspicious_indicators"]:
            result["warnings"].append(
                "Suspicious indicators found in PNG metadata."
            )

        if result["structural_errors"] or result["crc_errors"]:
            result["structure_status"] = "INVALID"

        elif result["trailing_data_bytes"] > 0:
            result["structure_status"] = "TRAILING_DATA"

        elif result["iend_found"]:
            result["structure_status"] = "VALID"

        result["warnings"] = list(dict.fromkeys(result["warnings"]))

        return result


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
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(path) as image:
                image_format = image.format
                image.verify()

            with Image.open(path) as image:
                width, height = image.size
                image_mode = image.mode
                frame_count = getattr(image, "n_frames", 1)
                is_animated = getattr(image, "is_animated", False)

                exif = image.getexif()
                exif_tags = [str(tag) for tag in exif.keys()]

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

    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError
    ) as error:
        raise ValueError(f"Invalid or unreadable image: {error}")

    if image_format is None:
        warnings_found.append(
            "Image format could not be identified."
        )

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

    png_structure = None

    if image_format == "PNG":
        png_structure = inspect_png_structure(path)

        warnings_found.extend(png_structure["warnings"])

    report = {
        "success": True,
        "filename": path.name,
        "file_size_bytes": file_size,
        "sha256": calculate_sha256(path),
        "image": image_info,
        "png_structure": png_structure,
        "warnings": warnings_found
    }

    return report


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python -m engine.image_analyzer <image_path>"
        )
        sys.exit(1)

    try:
        result = analyze_image(sys.argv[1])
        print(json.dumps(result, indent=4))

    except (ValueError, FileNotFoundError) as error:
        print(f"Analysis failed: {error}")
        sys.exit(1)
