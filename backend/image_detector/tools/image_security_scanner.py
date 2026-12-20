
import json
from pathlib import Path

from image_inspector import inspect_image
from embedded_data_detector import detect_appended_data


def scan_image(image_path):
    path = Path(image_path)

    # Step 1: Inspect image validity and metadata
    image_report = inspect_image(path)

    if "error" in image_report:
        return {
            "filename": path.name,
            "scan_status": "failed",
            "image_inspection": image_report,
        }

    # Step 2: Check for appended data
    appended_report = detect_appended_data(path)

    # Step 3: Collect security indicators
    indicators = []

    if image_report.get("extension_mismatch"):
        indicators.append("File extension does not match actual format.")

    if appended_report.get("appended_data_detected"):
        indicators.append("Extra data found after image ending marker.")

    # Step 4: Preliminary assessment
    if indicators:
        assessment = "needs_review"
    else:
        assessment = "no_basic_anomalies_detected"

    return {
        "filename": path.name,
        "scan_status": "completed",
        "security_assessment": assessment,
        "security_indicators": indicators,
        "image_inspection": image_report,
        "appended_data_inspection": appended_report,
        "important_note": (
            "This is a preliminary forensic inspection. "
            "It does not prove that an image is safe or malicious. "
            "Steganography and pixel-level manipulation require "
            "additional detection methods."
        ),
    }


if __name__ == "__main__":
    result = scan_image("test_image.png")
    print(json.dumps(result, indent=4))

