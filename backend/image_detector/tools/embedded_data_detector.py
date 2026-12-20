
from pathlib import Path
import struct


def detect_appended_data(image_path):
    path = Path(image_path)

    if not path.is_file():
        return {"error": "File not found"}

    data = path.read_bytes()
    result = {
        "file": path.name,
        "format": "unknown",
        "appended_data_detected": False,
        "details": "No supported image ending detected."
    }

    # PNG: standard end marker is IEND chunk
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        result["format"] = "PNG"
        marker = b"IEND"

        position = data.rfind(marker)
        if position != -1 and position + 8 <= len(data):
            end_position = position + 8
            if end_position < len(data):
                result["appended_data_detected"] = True
                result["details"] = (
                    f"{len(data) - end_position} extra bytes "
                    "found after PNG end marker."
                )
            else:
                result["details"] = "No extra bytes after PNG end marker."

    # JPEG: standard ending marker is FFD9
    elif data.startswith(b"\xff\xd8"):
        result["format"] = "JPEG"
        end_position = data.rfind(b"\xff\xd9")

        if end_position != -1:
            end_position += 2
            if end_position < len(data):
                result["appended_data_detected"] = True
                result["details"] = (
                    f"{len(data) - end_position} extra bytes "
                    "found after JPEG end marker."
                )
            else:
                result["details"] = "No extra bytes after JPEG end marker."

    return result


if __name__ == "__main__":
    result = detect_appended_data("test_image.png")

    for key, value in result.items():
        print(f"{key}: {value}")

