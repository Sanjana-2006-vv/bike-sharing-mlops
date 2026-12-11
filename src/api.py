"""FastAPI deployment service for Bike Sharing MLOps predictions and monitoring."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    FEATURE_COLUMNS,
    MODEL_PATH,
    MONITORING_REPORT_PATH,
    NEW_DRIFTED_BATCH_PATH,
    NEW_STABLE_BATCH_PATH,
    STATIC_DIR,
    THRESHOLDS,
)
from src.model import BikeDemandModel, load_model
from src.monitor import run_monitoring
from src.train import load_registry, train_and_register


class PredictionFeatures(BaseModel):
    """Validated input schema matching UCI Bike Sharing prediction features."""

    season: int = Field(2, ge=1, le=4, description="1=Spring, 2=Summer, 3=Fall, 4=Winter")
    yr: int = Field(0, ge=0, le=1, description="0=2011 baseline, 1=2012+ expansion")
    mnth: int = Field(6, ge=1, le=12, description="Month (1-12)")
    hr: int = Field(17, ge=0, le=23, description="Hour of day (0-23)")
    holiday: int = Field(0, ge=0, le=1, description="Public holiday (0 or 1)")
    weekday: int = Field(2, ge=0, le=6, description="Day of week (0=Sun..6=Sat)")
    workingday: int = Field(1, ge=0, le=1, description="Working day (0 or 1)")
    weathersit: int = Field(1, ge=1, le=4, description="Weather condition (1=Clear..4=Heavy Rain)")
    temp: float = Field(0.68, ge=0.0, le=1.0, description="Normalized temp (/41 C)")
    atemp: float = Field(0.64, ge=0.0, le=1.0, description="Normalized feels-like temp (/50 C)")
    hum: float = Field(0.52, ge=0.0, le=1.0, description="Normalized humidity (/100%)")
    windspeed: float = Field(0.19, ge=0.0, le=1.0, description="Normalized wind speed (/67)")


class BatchPredictionRequest(BaseModel):
    records: list[PredictionFeatures] = Field(..., min_length=1, max_length=500)


class MonitoringEvaluateRequest(BaseModel):
    batch_selector: str = Field(
        default="all",
        description="Which batch to evaluate: 'all', 'stable', or 'drifted'.",
    )


class AppState:
    model: BikeDemandModel | None = None
    registry: dict[str, Any] = {}


state = AppState()


def _reload_active_model() -> None:
    if MODEL_PATH.exists():
        state.model = load_model(MODEL_PATH)
    else:
        state.model = None
    state.registry = load_registry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _reload_active_model()
    yield


app = FastAPI(
    title="Bike Sharing Demand MLOps API",
    description="End-to-end MLOps service with joblib model inference, monitoring, and retraining.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, Any]:
    if state.model is None:
        _reload_active_model()
    return {
        "status": "ok" if state.model is not None else "model_not_loaded",
        "model_loaded": state.model is not None,
        "active_version": state.registry.get("active_version", 0),
        "model_path": str(MODEL_PATH),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    state.registry = load_registry()
    active = state.registry.get("active_model")
    if not active:
        raise HTTPException(status_code=404, detail="No trained model registered yet.")
    sanitized_active = {k: v for k, v in active.items() if k != "reference_profile"}
    return {
        "active_version": state.registry.get("active_version", 0),
        "active_model": sanitized_active,
        "thresholds": THRESHOLDS.__dict__,
        "history": state.registry.get("history", []),
    }


@app.post("/predict")
def predict(features: PredictionFeatures) -> dict[str, Any]:
    if state.model is None:
        _reload_active_model()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")

    t0 = time.perf_counter()
    row = pd.DataFrame([features.model_dump()])[FEATURE_COLUMNS]
    pred_val = float(state.model.predict(row)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "predicted_rentals": round(pred_val, 2),
        "predicted_rentals_rounded": int(round(pred_val)),
        "model_version": state.registry.get("active_version", 1),
        "inference_latency_ms": latency_ms,
        "input_features": features.model_dump(),
    }


@app.post("/predict/batch")
def predict_batch(payload: BatchPredictionRequest) -> dict[str, Any]:
    if state.model is None:
        _reload_active_model()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")

    t0 = time.perf_counter()
    df = pd.DataFrame([item.model_dump() for item in payload.records])[FEATURE_COLUMNS]
    preds = state.model.predict(df)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "count": len(preds),
        "model_version": state.registry.get("active_version", 1),
        "inference_latency_ms": latency_ms,
        "predictions": [
            {
                "predicted_rentals": round(float(p), 2),
                "predicted_rentals_rounded": int(round(float(p))),
            }
            for p in preds
        ],
    }


@app.get("/monitoring/report")
def get_monitoring_report(refresh: bool = False) -> dict[str, Any]:
    if not refresh and MONITORING_REPORT_PATH.exists():
        return json.loads(MONITORING_REPORT_PATH.read_text(encoding="utf-8"))
    return run_monitoring(save_report=True)


@app.post("/monitoring/evaluate")
def evaluate_monitoring(req: MonitoringEvaluateRequest) -> dict[str, Any]:
    selector = req.batch_selector.lower()
    if selector == "stable":
        batches = {"new_stable_batch (2011 Holdout)": NEW_STABLE_BATCH_PATH}
    elif selector == "drifted":
        batches = {"new_drifted_batch (2012 Expansion)": NEW_DRIFTED_BATCH_PATH}
    elif selector == "all":
        batches = None
    else:
        raise HTTPException(
            status_code=400,
            detail="batch_selector must be one of: 'all', 'stable', 'drifted'.",
        )
    return run_monitoring(batches=batches, save_report=(selector == "all"))


@app.post("/retrain")
def trigger_retraining() -> dict[str, Any]:
    """Retrain model on historical + newly collected labeled batches, reload joblib artifact, and re-run monitoring."""
    entry = train_and_register(retrain=True, reason="api_triggered_retraining")
    _reload_active_model()
    report = run_monitoring(save_report=True)
    return {
        "message": f"Retrained and promoted model v{entry['version']}.",
        "new_version": entry["version"],
        "reference_test_metrics": entry["reference_test_metrics"],
        "new_regime_holdout_metrics": entry.get("new_regime_holdout_metrics"),
        "monitoring_status_after_retrain": report["overall_status"],
        "report": report,
    }
