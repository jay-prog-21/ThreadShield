import asyncio
import gzip
import hashlib
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from PIL import Image

import api
from download_models import (
    PRIMARY_MODEL_ASSET,
    PRIMARY_MODEL_FILENAME,
    download_model,
    find_asset,
    models_for_download,
)
from production_inference import scan_primary_image
from spatial_features import extract_spatial_features


IMAGE_ROOT = Path(__file__).resolve().parents[1]


class StubModel:
    classes_ = np.asarray([0, 1])
    n_features_in_ = 218
    n_estimators = 200
    estimators_ = [None] * 200

    def __init__(self, prediction):
        self.prediction = prediction
        self.seen_shape = None

    def predict(self, features):
        self.seen_shape = features.shape
        return np.asarray([self.prediction])

    def predict_proba(self, features):
        self.seen_shape = features.shape
        if self.prediction == 1:
            return np.asarray([[0.08, 0.92]])
        return np.asarray([[0.91, 0.09]])


def write_png(directory, *, trailing_data=b""):
    path = Path(directory) / "sample.png"
    Image.new("RGB", (32, 32), (85, 120, 160)).save(path)
    if trailing_data:
        path.write_bytes(path.read_bytes() + trailing_data)
    return path


def png_bytes(size):
    buffer = io.BytesIO()
    Image.new("RGB", size, (85, 120, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


class ProductionInferenceTests(unittest.TestCase):
    def test_spatial_features_keep_the_verified_218_value_order(self):
        expected_hash = (
            "4986967cd8cd93b6143fcfb71de505754b81df3249bc8c164cfe6e07c8695b3f"
        )
        for filename in ("test_image.png", "test_image_with_payload.png"):
            features = extract_spatial_features(IMAGE_ROOT / filename)
            self.assertEqual(features.size, 218)
            self.assertEqual(
                hashlib.sha256(features.tobytes()).hexdigest(),
                expected_hash,
            )

    def test_primary_inference_reports_normal_and_steganography(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_png(directory)
            for prediction, expected in (
                (0, "NORMAL"),
                (1, "STEGANOGRAPHY_DETECTED"),
            ):
                with self.subTest(prediction=prediction):
                    model = StubModel(prediction)
                    result = scan_primary_image(path, model)

                    self.assertTrue(result["success"])
                    self.assertEqual(result["prediction"], expected)
                    self.assertEqual(result["models_total"], 1)
                    self.assertEqual(result["models_successful"], 1)
                    self.assertEqual(result["model_results"][0]["features"], 218)
                    self.assertEqual(model.seen_shape, (1, 218))

    def test_structural_anomaly_overrides_normal_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_png(directory, trailing_data=b"unexpected")
            result = scan_primary_image(path, StubModel(prediction=0))

        self.assertTrue(result["structural_anomaly"])
        self.assertEqual(result["prediction"], "SUSPICIOUS")
        self.assertEqual(result["assessment"], "STRUCTURAL_ANOMALY_DETECTED")
        self.assertTrue(result["review_required"])
        self.assertEqual(result["stego_probability"], 0.09)

    def test_model_failure_preserves_structural_partial_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_png(directory, trailing_data=b"unexpected")
            result = scan_primary_image(
                path,
                model_error="model artifact unavailable",
            )

        self.assertFalse(result["success"])
        self.assertEqual(result["ml_scan"], "FAILED")
        self.assertEqual(result["prediction"], "SUSPICIOUS")
        self.assertEqual(result["assessment"], "STRUCTURAL_ANOMALY_DETECTED")
        self.assertNotIn("stego_probability", result)
        self.assertEqual(result["models_failed"], 1)
        self.assertIn(
            "model artifact unavailable",
            result["failed_models"][0]["error"],
        )

    def test_multiframe_image_skips_ml_without_losing_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "animated.gif"
            frames = [
                Image.new("RGB", (32, 32), color)
                for color in ("red", "blue")
            ]
            frames[0].save(
                path,
                save_all=True,
                append_images=frames[1:],
                format="GIF",
            )
            result = scan_primary_image(path, StubModel(prediction=0))

        self.assertEqual(result["ml_scan"], "NOT_PERFORMED")
        self.assertEqual(result["models_total"], 0)
        self.assertEqual(result["prediction"], "INCONCLUSIVE")


class ModelLoadingTests(unittest.TestCase):
    def test_model_loader_caches_one_validated_instance(self):
        with tempfile.NamedTemporaryFile() as model_file:
            model_path = Path(model_file.name)
            model = StubModel(prediction=0)

            with (
                mock.patch.object(api, "PRIMARY_MODEL_PATH", model_path),
                mock.patch.object(api, "_primary_model", None),
                mock.patch.object(api, "_primary_model_error", None),
                mock.patch.object(api, "ExtraTreesClassifier", StubModel),
                mock.patch.object(api.joblib, "load", return_value=model) as load,
            ):
                with ThreadPoolExecutor(max_workers=8) as executor:
                    loaded = list(
                        executor.map(
                            lambda _: api.load_primary_model(),
                            range(16),
                        )
                    )

        self.assertEqual(load.call_count, 1)
        self.assertTrue(all(instance is model for instance in loaded))

    def test_model_loader_rejects_bad_feature_count(self):
        with tempfile.NamedTemporaryFile() as model_file:
            invalid_model = StubModel(prediction=0)
            invalid_model.n_features_in_ = 217

            with (
                mock.patch.object(api, "PRIMARY_MODEL_PATH", Path(model_file.name)),
                mock.patch.object(api, "_primary_model", None),
                mock.patch.object(api, "_primary_model_error", None),
                mock.patch.object(api, "ExtraTreesClassifier", StubModel),
                mock.patch.object(api.joblib, "load", return_value=invalid_model),
            ):
                with self.assertRaisesRegex(RuntimeError, "Expected 218 features"):
                    api.load_primary_model()

    def test_downloader_only_targets_primary_and_accepts_both_asset_formats(self):
        self.assertEqual(
            list(models_for_download()),
            [PRIMARY_MODEL_ASSET],
        )
        self.assertEqual(PRIMARY_MODEL_FILENAME, "extra_trees_tuned_v1.joblib.gz")
        self.assertEqual(
            find_asset({"extra_trees_tuned_v1.joblib": {}}, PRIMARY_MODEL_ASSET),
            ({}, False),
        )
        self.assertEqual(
            find_asset({"extra_trees_tuned_v1.joblib.gz": {}}, PRIMARY_MODEL_ASSET),
            ({}, True),
        )

    def test_downloader_installs_compressed_model_from_either_asset_format(self):
        raw_model = b"serialized model fixture"

        for source_compressed in (False, True):
            with self.subTest(source_compressed=source_compressed):
                with tempfile.TemporaryDirectory() as directory:
                    model_dir = Path(directory)
                    source_bytes = (
                        gzip.compress(raw_model, mtime=0)
                        if source_compressed
                        else raw_model
                    )
                    digest = hashlib.sha256(source_bytes).hexdigest()

                    def write_download(_asset, destination, _headers):
                        destination.write_bytes(source_bytes)

                    with (
                        mock.patch("download_models.MODEL_DIR", model_dir),
                        mock.patch(
                            "download_models.download_asset",
                            side_effect=write_download,
                        ),
                        mock.patch("download_models.validate_model"),
                    ):
                        download_model(
                            model_name=PRIMARY_MODEL_ASSET,
                            asset={
                                "name": (
                                    PRIMARY_MODEL_ASSET + (".gz" if source_compressed else "")
                                ),
                                "digest": f"sha256:{digest}",
                                "size": len(source_bytes),
                            },
                            compressed=source_compressed,
                            expected_type="ExtraTreesClassifier",
                            expected_features=218,
                            headers={},
                        )

                    installed = model_dir / PRIMARY_MODEL_FILENAME
                    with gzip.open(installed, "rb") as model_stream:
                        self.assertEqual(model_stream.read(), raw_model)
                    self.assertEqual(list(model_dir.iterdir()), [installed])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def test_health_lists_only_the_primary_model(self):
        with mock.patch.object(
            api,
            "load_primary_model",
            side_effect=AssertionError("Health must not load a model."),
        ):
            response = self.client.get("/health")

        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            body["model_files"],
            {"extra_trees_tuned_v1": api.PRIMARY_MODEL_PATH.is_file()},
        )
        self.assertEqual(body["primary_model"]["name"], "extra_trees_tuned_v1")

    def test_readiness_loads_primary_model_once(self):
        unloaded = {
            "name": "extra_trees_tuned_v1",
            "filename": api.PRIMARY_MODEL_FILENAME,
            "available": True,
            "loaded": False,
            "load_error": None,
            "ready": False,
        }
        loaded = {**unloaded, "loaded": True, "ready": True}
        with mock.patch.object(
            api,
            "_primary_model_status",
            side_effect=[unloaded, loaded],
        ), mock.patch.object(api, "load_primary_model") as load:
            response = self.client.get("/ready")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["success"])
        load.assert_called_once_with()

    def test_api_returns_json_503_with_partial_inference_result(self):
        failure = {
            "success": False,
            "ml_scan": "FAILED",
            "prediction": "INCONCLUSIVE",
        }
        with mock.patch("api.scan_image", return_value=failure):
            response = self.client.post(
                "/api/v1/scan/image",
                files={"file": ("sample.png", png_bytes((32, 32)), "image/png")},
            )

        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json()["success"])
        self.assertEqual(response.json()["scan_result"], failure)

    def test_api_rejects_images_above_pixel_limit(self):
        with mock.patch("api.scan_image") as scan:
            response = self.client.post(
                "/api/v1/scan/image",
                files={
                    "file": (
                        "too-large.png",
                        png_bytes((2001, 1000)),
                        "image/png",
                    )
                },
            )

        self.assertEqual(response.status_code, 413)
        self.assertIn("2,000,000 pixels", response.json()["detail"])
        scan.assert_not_called()

    def test_api_accepts_image_at_pixel_limit(self):
        success = {"success": True, "ml_scan": "COMPLETE"}
        with mock.patch("api.scan_image", return_value=success):
            response = self.client.post(
                "/api/v1/scan/image",
                files={
                    "file": (
                        "at-limit.png",
                        png_bytes((2000, 1000)),
                        "image/png",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["scan_result"], success)

    def test_api_rejects_corrupted_image_as_json_400(self):
        response = self.client.post(
            "/api/v1/scan/image",
            files={"file": ("bad.png", b"not a valid image", "image/png")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIsInstance(response.json()["detail"], str)

    def test_api_import_does_not_import_engine(self):
        command = (
            "import api, sys; "
            "assert not any(name == 'engine' or name.startswith('engine.') "
            "for name in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", command],
            cwd=IMAGE_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class ApiConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_inference_requests_are_serialized(self):
        state_lock = threading.Lock()
        active = 0
        maximum_active = 0

        def delayed_scan(image_path):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.05)
            with state_lock:
                active -= 1
            return {"success": True, "ml_scan": "COMPLETE"}

        transport = ASGITransport(app=api.app)
        async with AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            with mock.patch("api.scan_image", side_effect=delayed_scan):
                responses = await asyncio.gather(
                    *(
                        client.post(
                            "/api/v1/scan/image",
                            files={
                                "file": (
                                    f"sample-{index}.png",
                                    png_bytes((32, 32)),
                                    "image/png",
                                )
                            },
                        )
                        for index in range(2)
                    )
                )

        self.assertEqual([response.status_code for response in responses], [200, 200])
        self.assertEqual(maximum_active, 1)


if __name__ == "__main__":
    unittest.main()
