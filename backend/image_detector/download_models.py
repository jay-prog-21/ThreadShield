
import gzip
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import joblib


OWNER = "jay-prog-21"
REPO = "ThreadShield"
TAG = "v1.0.0-models"
PRIMARY_MODEL_ASSET = "extra_trees_tuned_v1.joblib"
PRIMARY_MODEL_FILENAME = PRIMARY_MODEL_ASSET + ".gz"
EXPECTED_ESTIMATORS = 200

MODEL_DIR = Path(__file__).resolve().parent / "models"

MODELS = {
    PRIMARY_MODEL_ASSET: {
        "features": 218,
        "type": "ExtraTreesClassifier",
    },
}


def models_for_download():
    """Return the single production model asset."""
    return MODELS.copy()


def get_token():
    """Get the GitHub token configured for this deployment."""

    token = os.environ.get("GITHUB_TOKEN")

    if token and token.strip():
        return token.strip()

    raise RuntimeError(
        "GitHub authentication unavailable. Set GITHUB_TOKEN."
    )


def calculate_sha256(path, *, decompress=False):
    """Calculate SHA-256 checksum."""

    digest = hashlib.sha256()

    opener = gzip.open if decompress else open
    with opener(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_model(
    path,
    expected_type,
    expected_features,
    expected_estimators=EXPECTED_ESTIMATORS,
):
    """Validate the production estimator and its trained shape."""

    model = joblib.load(path)

    actual_type = type(model).__name__
    actual_features = getattr(
        model,
        "n_features_in_",
        None,
    )

    if actual_type != expected_type:
        raise RuntimeError(
            f"Invalid estimator type: expected "
            f"{expected_type}, got {actual_type}"
        )

    if actual_features != expected_features:
        raise RuntimeError(
            f"Invalid feature count: expected "
            f"{expected_features}, got {actual_features}"
        )

    if getattr(model, "n_estimators", None) != expected_estimators:
        raise RuntimeError(
            f"Invalid estimator count: expected {expected_estimators}."
        )

    if len(getattr(model, "estimators_", ())) != expected_estimators:
        raise RuntimeError(
            f"Invalid fitted estimator count: expected {expected_estimators}."
        )

    return True


def find_asset(assets, model_name):
    """Find either compressed or uncompressed release asset."""

    compressed_name = model_name + ".gz"

    if model_name in assets:
        return assets[model_name], False

    if compressed_name in assets:
        return assets[compressed_name], True

    raise RuntimeError(
        f"Missing GitHub release asset: {model_name} "
        f"(or {compressed_name})"
    )


def download_asset(asset, destination, headers):
    """Download an asset and verify its size and SHA-256."""

    expected_digest = asset.get("digest")
    expected_size = asset.get("size")

    if not expected_digest or not expected_digest.startswith("sha256:"):
        raise RuntimeError(
            f"Missing SHA-256 digest for asset: {asset['name']}"
        )

    if not isinstance(expected_size, int) or expected_size < 0:
        raise RuntimeError(
            f"Missing or invalid size for asset: {asset['name']}"
        )

    expected_digest = expected_digest.removeprefix("sha256:").lower()
    if (
        len(expected_digest) != 64
        or any(
            character not in "0123456789abcdef"
            for character in expected_digest
        )
    ):
        raise RuntimeError(
            f"Invalid SHA-256 digest for asset: {asset['name']}"
        )

    request = urllib.request.Request(
        asset["url"],
        headers={
            **headers,
            "Accept": "application/octet-stream",
        },
    )

    digest = hashlib.sha256()
    downloaded_size = 0

    try:
        with urllib.request.urlopen(
            request,
            timeout=600,
        ) as response:

            with destination.open("wb") as output:

                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    output.write(chunk)
                    digest.update(chunk)
                    downloaded_size += len(chunk)

        if downloaded_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {asset['name']}: "
                f"expected {expected_size}, "
                f"got {downloaded_size}"
            )

        if digest.hexdigest() != expected_digest:
            raise RuntimeError(
                f"SHA-256 verification failed: {asset['name']}"
            )

    except Exception:
        if destination.exists():
            destination.unlink()
        raise


def download_model(
    model_name,
    asset,
    compressed,
    expected_type,
    expected_features,
    headers,
):
    """Download, verify and install one model."""

    destination = MODEL_DIR / PRIMARY_MODEL_FILENAME
    download_temp = MODEL_DIR / (
        f".{model_name}.download{'.gz' if compressed else ''}"
    )
    model_temp = MODEL_DIR / f".{PRIMARY_MODEL_FILENAME}.validated.gz"

    expected_digest = asset.get("digest") or ""
    release_digest = (
        expected_digest.removeprefix("sha256:").lower()
        if expected_digest.startswith("sha256:")
        else ""
    )

    if destination.is_file():

        print(
            f"\nChecking existing model: {model_name}",
            flush=True,
        )

        try:
            matches_release = (
                calculate_sha256(
                    destination,
                    decompress=not compressed,
                )
                == release_digest
            )

            if matches_release:
                validate_model(
                    destination,
                    expected_type,
                    expected_features,
                )

                print(
                    f"Verified existing model: {model_name}",
                    flush=True,
                )

                return

        except Exception as error:
            print(
                f"Existing model needs replacement: {error}",
                flush=True,
            )

    print(
        f"\nDownloading: {asset['name']}",
        flush=True,
    )

    try:
        download_asset(
            asset,
            download_temp,
            headers,
        )

        if compressed:
            validate_model(
                download_temp,
                expected_type,
                expected_features,
            )
            os.replace(download_temp, model_temp)

        else:
            with download_temp.open("rb") as source:
                with gzip.open(model_temp, "wb", compresslevel=6) as output:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)

        validate_model(
            model_temp,
            expected_type,
            expected_features,
        )

        if not compressed and calculate_sha256(
            model_temp,
            decompress=True,
        ) != release_digest:
            raise RuntimeError(
                f"SHA-256 verification failed after compression: {model_name}"
            )

        os.replace(model_temp, destination)

        print(
            f"Successfully installed: {model_name}",
            flush=True,
        )

    finally:
        for temporary in (download_temp, model_temp):
            if temporary.exists():
                temporary.unlink()


def main():
    selected_models = models_for_download()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    token = get_token()

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "ThreadShield",
    }

    release_url = (
        f"https://api.github.com/repos/{OWNER}/{REPO}"
        f"/releases/tags/{TAG}"
    )

    request = urllib.request.Request(
        release_url,
        headers=headers,
    )

    print(
        "Fetching GitHub model release...",
        flush=True,
    )

    with urllib.request.urlopen(
        request,
        timeout=60,
    ) as response:

        release = json.loads(response.read())

    if release.get("tag_name") != TAG:
        raise RuntimeError(
            "Unexpected GitHub release tag."
        )

    assets = {
        asset["name"]: asset
        for asset in release.get("assets", [])
    }

    print(
        f"Release: {release['tag_name']}",
        flush=True,
    )

    print(
        f"Expected models: {len(selected_models)}",
        flush=True,
    )

    # Check all assets before beginning downloads.
    resolved_assets = {}

    for model_name, specification in selected_models.items():

        asset, compressed = find_asset(
            assets,
            model_name,
        )

        resolved_assets[model_name] = (
            asset,
            compressed,
            specification,
        )

    # Download and validate every model.
    for model_name, (
        asset,
        compressed,
        specification,
    ) in resolved_assets.items():

        download_model(
            model_name=model_name,
            asset=asset,
            compressed=compressed,
            expected_type=specification["type"],
            expected_features=specification["features"],
            headers=headers,
        )

    # Final verification.
    print(
        "\nPerforming final verification...",
        flush=True,
    )

    for model_name, specification in selected_models.items():

        model_path = MODEL_DIR / PRIMARY_MODEL_FILENAME

        if not model_path.is_file():
            raise RuntimeError(
                f"Model missing after download: {model_name}"
            )

        validate_model(
            model_path,
            specification["type"],
            specification["features"],
        )

        print(
            f"VERIFIED: {model_name}",
            flush=True,
        )

    print(
        f"\nSUCCESS: All {len(selected_models)} required model(s) "
        "are present, verified and validated.",
        flush=True,
    )


if __name__ == "__main__":
    main()
