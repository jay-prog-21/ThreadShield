# Architecture

```mermaid
flowchart LR
  CSV[Untrusted local CSV] --> Validate[Schema and URL validation]
  Validate --> Split[Hostname-grouped split]
  Split --> Train[Train-only scaler and classifier]
  Train --> Report[Validation threshold and test report]
  Train --> Artifact[Strict JSON artifact]
  Client[Untrusted HTTP client] --> Gateway[Authentication, TLS, rate limit]
  Gateway --> API[FastAPI input and resource limits]
  API --> Features[Lexical feature extraction]
  Artifact --> Predict[Bounded inference]
  Features --> Predict
  Predict --> Score[Score and explanation]
```

## Components and data flow

The CLI reads an operator-provided CSV, validates rows and labels, groups by hostname, creates three deterministic partitions, extracts lexical features, fits a scaler and logistic regression on training only, selects a threshold on validation, then reports held-out test metrics. It stores a small, human-inspectable JSON artifact and metadata. The API validates requests, applies limits and optional key authentication, loads that artifact at startup, and performs inference in a bounded worker pool. It returns a probability and local contributions without logging URLs.

## Trust boundaries

CSV files, URLs, HTTP bodies, headers, and model artifacts cross into the application as untrusted data. The API performs no URL network operations. The gateway boundary should provide TLS, client identity, authorization, and rate limiting. The deployment operator controls the model artifact path and must protect it against replacement; the embedded checksum is an integrity check, not a cryptographic provenance guarantee.

## Model lifecycle and deployment

Version the feature schema with the JSON artifact format and increment model versions for retraining. Validate and review the report and data lineage before promotion. Keep raw datasets and model artifacts out of Git. For local service use, train first and start Uvicorn. Docker copies the pre-trained artifact into a non-root image and runs read-only with process and resource limits. Prometheus scrapes `/metrics` through an authenticated path.
