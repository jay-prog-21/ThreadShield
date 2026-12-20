"""HTTP API for the Tranco membership URL classifier."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference.predict import TrancoURLPredictor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "tranco_only"
MODEL_DIR = PROJECT_ROOT / "models" / MODEL_NAME
REPORT_DIR = PROJECT_ROOT / "reports" / MODEL_NAME
TRANCO_PATH = PROJECT_ROOT / "dataset/raw/tranco/tranco_YZQXG.csv"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = TrancoURLPredictor(
        checkpoint_path=MODEL_DIR / "best.pt",
        tokenizer_path=MODEL_DIR / "tokenizer.json",
        summary_path=REPORT_DIR / "training_summary.json",
        tranco_path=TRANCO_PATH,
        device="auto",
        batch_size=128,
    )
    yield
    app.state.predictor = None


app = FastAPI(
    title="URL-DET Tranco Membership Classifier",
    description=(
        "Classifies NORMAL when the PSL registrable domain appears in the "
        "Tranco reference list and PHISHING otherwise. PHISHING is a heuristic "
        "label, not confirmation of malicious activity."
    ),
    version="5.0.0",
    lifespan=lifespan,
)


class URLRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    include_transformer_diagnostics: bool = False


class BatchURLRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=128)
    include_transformer_diagnostics: bool = False


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "URL-DET Tranco Membership Classifier",
        "status": "running",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        return {"status": "unavailable", "model": MODEL_NAME}
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "model_version": predictor.model_version,
        "tranco_registrable_domain_count": len(predictor.tranco_domains),
        "device": str(predictor.device),
        "decision_rule": "Tranco registrable-domain membership only",
    }


@app.post("/predict")
def predict(request: URLRequest) -> dict[str, Any]:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Tranco URL model is not loaded."
        )
    try:
        return {
            "success": True,
            **predictor.predict(
                request.url,
                include_transformer_diagnostics=request.include_transformer_diagnostics,
            ),
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/predict/batch")
def predict_batch(request: BatchURLRequest) -> dict[str, Any]:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Tranco URL model is not loaded."
        )
    try:
        results = predictor.predict_batch(
            request.urls,
            include_transformer_diagnostics=request.include_transformer_diagnostics,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"success": True, "count": len(results), "results": results}
