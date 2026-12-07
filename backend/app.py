"""FastAPI application entrypoint serving both the Fraud Detection API and Frontend UI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIR, SAMPLE_DATA_DIR, SAMPLE_PRESETS
from backend.model_service import model_service
from backend.schemas import BatchPredictionResponse, ModelId, PredictionResponse, TransactionInput


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload ML pipelines on server startup for zero-cold-start predictions."""
    model_service.load_models()
    yield


app = FastAPI(
    title="Online Payment Fraud Detection API",
    description=(
        "REST API wrapping the trained scikit-learn fraud detection pipelines "
        "(Random Forest & Logistic Regression) from notebook/fraud.ipynb."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict:
    """Return service status and loaded model availability."""
    model_service.ensure_loaded()
    return {
        "status": "ok" if model_service.models else "degraded",
        "loaded_models": list(model_service.models.keys()),
        "load_errors": model_service.load_errors,
    }


@app.get("/api/models")
def list_models() -> dict:
    """Return deployed models, benchmark metrics, feature importances, and dataset summary."""
    return model_service.get_models_metadata()


@app.get("/api/samples")
def list_samples() -> dict:
    """Return curated sample transactions for quick UI testing."""
    return {"presets": SAMPLE_PRESETS}


@app.get("/api/samples/csv")
def download_sample_csv() -> FileResponse:
    """Serve the bundled sample CSV file for one-click batch screening."""
    csv_path = SAMPLE_DATA_DIR / "sample_transactions.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV file not found.")
    return FileResponse(
        path=csv_path,
        media_type="text/csv",
        filename="sample_transactions.csv",
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict_transaction(payload: TransactionInput) -> PredictionResponse:
    """Score a single financial transaction for fraud risk."""
    try:
        return model_service.predict_single(payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@app.post("/api/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...),
    model_id: ModelId = Form("random_forest"),
    threshold: float = Form(0.5),
) -> BatchPredictionResponse:
    """Score a batch of transactions from an uploaded CSV file."""
    if not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=422, detail="Threshold must be between 0.05 and 0.95.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return model_service.predict_batch_csv(
            csv_bytes=content,
            model_id=model_id,
            threshold=threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {exc}") from exc


if FRONTEND_DIR.exists():
    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
