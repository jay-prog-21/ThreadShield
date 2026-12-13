# Security review

## Threat model and attack surface

The adversary can submit URL strings, JSON bodies, headers, and potentially a poisoned CSV. An attacker with local artifact write access can attempt to substitute model parameters. Availability, classification integrity, and URL confidentiality are the principal assets. Untrusted URLs may contain embedded secrets, so logs omit them.

## Trust boundaries and controls

- URL input is limited to absolute HTTP(S), 2048 characters, valid host labels, and no embedded credentials or control characters. No DNS or HTTP request is made, preventing URL-driven SSRF by design.
- FastAPI/Pydantic validates schemas. The body limit, batch limit, bounded worker pool, queue wait, and inference timeout reduce resource exhaustion. Put per-client request rate limits and TLS at a gateway.
- Production mode requires an API key. Use a secret manager and rotate keys. The included shared-key mode does not implement tenant roles; enforce identity and object/function authorization at the gateway for multi-tenant deployments. UUIDs must never substitute for authorization.
- Models are JSON with strict schema and finite numbers. Python pickle/joblib loading is absent. A checksum detects corruption, while trusted artifact storage and release review establish provenance.
- Docker uses non-root, read-only filesystem, dropped capabilities, no-new-privileges, and CPU/memory/process caps. CI runs Ruff, mypy, pytest, Bandit, and pip-audit.

## OWASP considerations and abuse cases

Input validation addresses injection-like malformed inputs; there is no shell command execution, URL fetch, or database query. API key validation uses constant-time comparison. The service returns generic internal errors and disables interactive docs by default. Flooding, model probing, and data poisoning remain relevant: restrict ingress, monitor quotas, review dataset sources, and inspect retraining changes. Do not send sensitive URLs to external telemetry or enrichment services.

## Residual risks

The shared API key is coarse authentication, not full identity/authorization. The `Content-Length` header cannot be trusted, so the body is also measured after read; front-end proxies should impose their own byte cap to avoid buffering large bodies. A timed-out worker can finish after the HTTP timeout but remains counted against the worker capacity until complete. False negatives and false positives remain possible. Periodic dependency updates, authenticated model release procedures, and real incident review are needed.
