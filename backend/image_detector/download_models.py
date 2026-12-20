import hashlib
import json
import os
import urllib.request
from pathlib import Path

OWNER = "jay-prog-21"
REPO = "ThreadShield"
TAG = "v1.0.0-models"

MODEL_DIR = Path(__file__).resolve().parent / "models"

MODELS = [
    "lsb_extra_trees_tuned_v1.joblib",
    "lsb_random_forest.joblib",
    "lsb_random_forest_spatial_v1.joblib",
    "lsb_random_forest_tuned_v2.joblib",
    "lsb_random_forest_v2.joblib",
]


def main():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is missing")

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "ThreadShield",
    }

    url = (
        f"https://api.github.com/repos/{OWNER}/{REPO}"
        f"/releases/tags/{TAG}"
    )

    request = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(request, timeout=60) as response:
        release = json.loads(response.read())
        assets = {asset["name"]: asset for asset in release["assets"]}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for name in MODELS:
        if name not in assets:
            raise RuntimeError(f"Release asset missing: {name}")

        asset = assets[name]
        expected = asset["digest"].replace("sha256:", "")
        destination = MODEL_DIR / name

        print(f"Downloading {name}...", flush=True)

        download_request = urllib.request.Request(
            asset["url"],
            headers={
                **headers,
                "Accept": "application/octet-stream",
            },
        )

        temporary = destination.with_suffix(".download")
        digest = hashlib.sha256()

        try:
            with urllib.request.urlopen(download_request, timeout=600) as response:
                with temporary.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        digest.update(chunk)

            if digest.hexdigest() != expected:
                raise RuntimeError(f"SHA-256 mismatch: {name}")

            os.replace(temporary, destination)
            print(f"Verified: {name}", flush=True)

        finally:
            if temporary.exists():
                temporary.unlink()

    print("All five models downloaded and verified.")


if __name__ == "__main__":
    main()