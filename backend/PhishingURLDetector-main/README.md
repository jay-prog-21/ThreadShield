# PhishingURLDetector

Lexical phishing URL detection with a reproducible logistic regression baseline, local inference CLI, and bounded FastAPI service. The detector never resolves, opens, or downloads a submitted URL.

## Overview

The project scores an HTTP(S) URL from its text and returns a phishing probability, a decision at a validation-selected threshold, and the strongest local feature contributions. It supports analyst triage; it does not establish that a site is safe or malicious.

## Features

- Pure lexical feature extraction with no network access or URL fetch.
- Hostname-grouped train/validation/test splitting, balanced training weights, and held-out evaluation.
- Strict JSON model artifact with feature schema and SHA-256 integrity check; no pickle loading.
- Request, batch, body-size, concurrency, and inference-time bounds.
- Optional API key, structured metadata-free request logs, Prometheus metrics, Docker and CI.

## Architecture

```mermaid
flowchart LR
    A[CSV URL and label] --> B[Validate and deduplicate]
    B --> C[Hostname group split]
    C --> D[Lexical feature extraction]
    D --> E[Scaler and logistic regression]
    E --> F[Validation threshold]
    F --> G[JSON model and held-out metrics]
    H[Client URL] --> I[FastAPI validation and limits]
    I --> J[Same feature extraction]
    G --> K[Bounded inference]
    J --> K
    K --> L[Probability and feature contributions]
```

## How It Works

Training reads only `URL` and `label` from the CSV. A hostname cannot occur across the three splits. Scaling is fitted on training data only; the decision threshold is selected on validation data only. The untouched test partition supplies reported metrics. Inference applies the saved means, scales, coefficients, and threshold to the same versioned feature order.

## Machine Learning Approach

Scikit-learn logistic regression uses `class_weight="balanced"` and a configurable regularization strength. A standard scaler and deterministic seed support reproducibility. Local explanations are signed contributions of standardized features to the log odds; they are indicators of model behavior, not causal proof. Confidence is the predicted-class probability and may be miscalibrated under distribution shift.

## Dataset

Use the [UCI PhiUSIIL Phishing URL dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) by Prasad and Chandra (2024), licensed CC BY 4.0. Download the official CSV manually from that page and place it at `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`. This repository does not redistribute it. The expected columns are `URL` and `label`; UCI label `0` means phishing and `1` means legitimate. Other dataset columns are deliberately ignored because many rely on webpage contents or derived reputation features unavailable at URL-only inference time. Training rejects missing or invalid values, conflicting duplicate labels, oversized inputs, and single-class data. The source dataset's collection period and labeling process can limit performance on new campaigns.

## Features Used

URL and hostname length, dot and subdomain counts, digit and special-character ratios, HTTPS scheme, IP-address host indicator, suspicious keyword count, path and query length, Shannon entropy, punycode indicator, hyphen count, `@` count, and percent-encoding count. Feature code never performs DNS resolution or HTTP requests. A HTTPS scheme is a lexical fact, not proof of trust.

## Model Training

`configs/training.json` specifies the seed, split fractions, maximum input size, row limit, logistic regression `C`, and iteration cap. Group splitting uses the hostname. Training writes `models/model.json` and `models/model.metadata.json`. The metadata includes dataset SHA-256, configuration, split counts, threshold selection method, test metrics, and model version. Model artifacts stay out of Git; register and review them in your deployment process.

## Model Evaluation

The held-out test set preserves the source class distribution. Repeated hostnames cannot leak across partitions. The `evaluate` command displays the persisted training report; it does not tune or rerun on test data. For production use, evaluate on a later time window and on domains absent from training, then measure drift and human-reviewed false positives.

## Metrics

The training report includes precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, false-negative rate, confusion matrix, and class support. The confusion matrix rows are actual `[legitimate, phishing]` and columns are predicted `[legitimate, phishing]`. No benchmark score is claimed until a dataset is trained. The API exposes Prometheus counters for requests, predictions, errors, and an inference latency histogram at `/metrics`.

## API

`GET /health`, `GET /ready`, `GET /version`, `POST /api/v1/predict`, `POST /api/v1/batch-predict`, and `GET /metrics`. `/ready` returns 503 until a valid model exists. Prediction and metrics endpoints require `X-API-Key` when `API_KEY` is set. Production mode refuses to start without a key of at least 24 characters. Response schemas include prediction, confidence, risk score, version, and five signed feature contributions. Internal model coefficients are not exposed.

## Installation

Requires Python 3.12+ and a supported build toolchain for NumPy/scikit-learn. From a fresh clone:

```bash
git clone https://github.com/Arjunren/PhishingURLDetector.git
cd PhishingURLDetector
python -m venv .venv
# Activate .venv using your shell's standard command.
python -m pip install -e ".[dev]"
pre-commit install
```

## Configuration

Copy `.env.example` to `.env` and edit it. The app reads settings using Pydantic. Training settings live in `configs/training.json`. Keep `.env`, raw data, and model artifacts local or in a controlled artifact store.

## Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `APP_ENV` | `development`, `test`, or `production` | `development` |
| `LOG_LEVEL` | Structured log level | `INFO` |
| `MODEL_PATH` | Local JSON artifact | `models/model.json` |
| `API_HOST`, `API_PORT` | Serving bind parameters | `127.0.0.1`, `8000` |
| `API_KEY` | Shared key for inference and metrics | empty in development |
| `MAX_BATCH_SIZE` | Maximum URLs per call | `100` |
| `MAX_REQUEST_BYTES` | Body size limit | `1048576` |
| `MAX_CONCURRENT_INFERENCE` | Worker count and queue admission cap | `4` |
| `INFERENCE_TIMEOUT_SECONDS` | Queue and response timeout | `2` |

## Running Locally

Download the official dataset first, train the model, then run `make serve` (or `uvicorn phishing_url_detector.api:app --host 127.0.0.1 --port 8000`). A fresh clone without a model starts but `/ready` returns 503. For an end-to-end smoke test without the research dataset, run `python scripts/generate_test_data.py`, then `phishing-url-detector train --dataset data/processed/synthetic.csv`; synthetic fixtures do not establish detection quality.

## Running with Docker

Train locally before building so `models/model.json` is copied into the image. Put a strong placeholder-replacing `API_KEY` in `.env` and set `APP_ENV=production`. Run `docker compose build && docker compose up`. Compose binds to loopback, drops Linux capabilities, uses a read-only root filesystem and CPU/memory/process limits. The container runs as a non-root user. Put an authenticated gateway with a per-client rate limit in front of any shared deployment.

## Training the Model

```bash
phishing-url-detector train --dataset data/raw/PhiUSIIL_Phishing_URL_Dataset.csv --model models/model.json --config configs/training.json --version 1.0.0
```

Use a new semantic model version for changed features or training data. Deploy the matching feature code and artifact together. Review the metadata report before promoting an artifact.

## Running Inference

```bash
phishing-url-detector predict "https://example.org/login"
phishing-url-detector evaluate
```

## API Examples

```bash
curl -H 'Content-Type: application/json' -H 'X-API-Key: replace-with-configured-key' \
  -d '{"url":"https://example.org/login"}' http://127.0.0.1:8000/api/v1/predict
curl -H 'Content-Type: application/json' -H 'X-API-Key: replace-with-configured-key' \
  -d '{"urls":["https://example.org/","http://example.net/verify"]}' \
  http://127.0.0.1:8000/api/v1/batch-predict
```

Example response shape: `{"prediction":"phishing","confidence":0.95,"risk_score":95,"model_version":"1.0.0","top_contributing_features":[{"feature":"url_length","contribution":0.42}]}`. Values depend on the trained model.

## Testing

Run `make lint`, `make typecheck`, `make test`, and `make security`. Tests cover feature extraction, grouped splitting, model round trips, corrupt artifacts, API validation, authentication, oversized requests, and health endpoints. Tests use synthetic data and do not access live suspicious infrastructure.

## Security

Input URLs are parsed as data and never fetched. The API rejects non-HTTP(S) schemes, embedded credentials, malformed hosts, invalid content types, and oversized bodies. JSON artifact loading checks format, feature order, finite numeric values, length, and checksum. SHA-256 detects accidental or unsanctioned changes but is not a signature; artifact provenance and filesystem permissions remain deployment responsibilities. Production requests require a key; use TLS and gateway authentication, authorization, and rate limits when exposed beyond localhost. Logs include path, status and duration only; no URL or key is logged. See `docs/security.md`.

## Project Structure

`src/phishing_url_detector/` contains extraction, training, artifact handling, CLI, settings, and API. `configs/` holds training hyperparameters; `data/` holds ignored datasets; `models/` holds ignored artifacts; `tests/` separates unit, integration, and security checks; `docs/` contains architecture, security, and model notes; `.github/workflows/ci.yml` runs quality gates.

## Monitoring and Observability

Scrape `/metrics` with the configured API key over a trusted path. Track request status, prediction latency, errors, predicted phishing proportion, and model readiness. Alert on latency or 5xx spikes, and review false positives/negatives from labeled analyst feedback. Avoid logging raw URLs because they can contain tokens and personal data.

## Limitations

Lexical features miss content-only phishing, compromised trusted sites, and newly evolved URL patterns. Shorteners and redirects obscure the destination. Probabilities may be miscalibrated under drift. Hostname grouping reduces one form of leakage but is not a time-based prospective study. The service does not deduplicate customer requests or provide tenant authorization; place it behind an appropriate gateway for multi-tenant use.

## Future Improvements

Add time-sliced evaluation, calibration, drift monitoring, reviewed analyst labels, and a second-stage sandboxed enrichment service with strict network egress controls. Consider signed model provenance and authenticated per-tenant quotas.

## Responsible Use

Use predictions as decision support, not as an automatic block or a guarantee of safety. Do not visit candidate phishing URLs during data preparation or testing. Respect dataset attribution and avoid uploading sensitive URLs to external services.

## Contributing

Open an issue with a reproducible bug report or submit a focused pull request. Run lint, type checking, tests, and security checks. Do not include live malicious samples, personal data, or credentials.

## License

Code is MIT licensed. The recommended UCI dataset has its own CC BY 4.0 terms and is not included.
