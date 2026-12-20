import json
import urllib.request
import urllib.error


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b"


def explain_scan_result(scan_result):
    """
    Use Qwen to explain the existing ML scan.
    Qwen does not make or change detection predictions.
    """

    system_prompt = """
You are ThreadShield AI, an image security explanation assistant.

Your job is to explain the results of an existing image steganography
detection pipeline.

Important rules:
1. Never change or override the ML model predictions.
2. Never claim that hidden data definitely exists unless the scan
   result explicitly establishes that.
3. Explain model agreement and disagreement clearly.
4. State the exact review_recommended value from the scan.
5. If review_recommended is false, never recommend manual review.
6. If review_recommended is true, explain the actual reason.
7. A NORMAL prediction does not prove that an image is safe.
8. Never claim that an image is completely safe or completely clean.
9. Do not invent image contents, hidden messages, or malware.
10. Do not claim to have visually inspected the image.
11. Keep the explanation beginner-friendly and concise.
12. Clearly distinguish potential steganography from confirmed threats.
13. Never contradict the assessment or model agreement status.
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    "Explain this ThreadShield image scan result:\n"
                    + json.dumps(scan_result, indent=2)
                )
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))

        explanation = (
            result.get("message", {}).get("content", "").strip()
        )

        if not explanation:
            raise ValueError("Qwen returned an empty explanation.")

        return {
            "available": True,
            "model": MODEL_NAME,
            "explanation": explanation
        }

    except Exception as exc:
        return {
            "available": False,
            "model": MODEL_NAME,
            "error": f"{type(exc).__name__}: {exc}"
        }
