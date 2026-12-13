from fastapi.testclient import TestClient

from phishing_url_detector.api import create_app
from phishing_url_detector.artifact import Model
from phishing_url_detector.config import Settings


def client(model: Model, **overrides: object) -> TestClient:
    config = Settings(app_env="test", api_key="test-secret", **overrides)
    return TestClient(create_app(config, model))


def test_health_and_inference(model: Model) -> None:
    api = client(model)
    assert api.get("/health").json() == {"status": "ok"}
    assert api.get("/ready").status_code == 200
    assert api.get("/version").json()["model"] == "test-1"
    response = api.post(
        "/api/v1/predict",
        headers={"X-API-Key": "test-secret"},
        json={"url": "https://example.org/login"},
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in {"phishing", "legitimate"}
    assert len(response.json()["top_contributing_features"]) == 5


def test_rejects_bad_requests(model: Model) -> None:
    api = client(model, max_batch_size=2, max_request_bytes=1024)
    headers = {"X-API-Key": "test-secret"}
    assert api.post("/api/v1/predict", json={"url": "https://example.org"}).status_code == 401
    assert api.post("/api/v1/predict", headers=headers, json={}).status_code == 422
    assert (
        api.post("/api/v1/predict", headers=headers, json={"url": "file:///etc/passwd"}).status_code
        == 422
    )
    assert (
        api.post(
            "/api/v1/predict", headers={**headers, "Content-Type": "text/plain"}, content="hello"
        ).status_code
        == 415
    )
    assert (
        api.post(
            "/api/v1/batch-predict", headers=headers, json={"urls": ["https://example.org"] * 3}
        ).status_code
        == 413
    )
    assert (
        api.post(
            "/api/v1/predict", headers=headers, json={"url": "https://example.org/" + "a" * 1020}
        ).status_code
        == 413
    )
