PYTHON ?= python
DATASET ?= data/raw/PhiUSIIL_Phishing_URL_Dataset.csv

.PHONY: install lint format typecheck test security train evaluate serve docker-build docker-up
install:
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install
lint:
	ruff check .
format:
	ruff format .
typecheck:
	mypy src
test:
	pytest -q
security:
	bandit -q -r src
	pip-audit --requirement requirements.txt
train:
	phishing-url-detector train --dataset "$(DATASET)"
evaluate:
	phishing-url-detector evaluate
serve:
	uvicorn phishing_url_detector.api:app --host 127.0.0.1 --port 8000
docker-build:
	docker compose build
docker-up:
	docker compose up
