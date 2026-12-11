"""End-to-end tests for data pipeline, joblib persistence, monitoring thresholds, and FastAPI."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import (
    ARCHIVE_DIR,
    FEATURE_COLUMNS,
    MODEL_PATH,
    MONITORING_REPORT_PATH,
    NEW_DRIFTED_BATCH_PATH,
    NEW_STABLE_BATCH_PATH,
    REFERENCE_TEST_PATH,
    REGISTRY_PATH,
    TARGET_COLUMN,
    TRAIN_PATH,
)
from src.data_pipeline import prepare_datasets
from src.model import BikeDemandModel, load_model, save_model
from src.monitor import evaluate_batch_against_reference, run_monitoring
from src.train import train_and_register


@pytest.fixture(scope="module")
def prepared_data() -> None:
    counts = prepare_datasets(force=False)
    assert counts["train.csv"] > 5000
    assert counts["reference_test.csv"] > 1000
    assert counts["new_stable_batch.csv"] > 1000
    assert counts["new_drifted_batch.csv"] > 1000


def test_joblib_roundtrip_prediction_parity(prepared_data: None, tmp_path: Path) -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(REFERENCE_TEST_PATH)

    model = BikeDemandModel(n_rff_components=300, random_state=7)
    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])
    original_preds = model.predict(test_df[FEATURE_COLUMNS].head(25))

    artifact = tmp_path / "test_model.joblib"
    save_model(model, artifact)
    assert artifact.exists()

    loaded = load_model(artifact)
    loaded_preds = loaded.predict(test_df[FEATURE_COLUMNS].head(25))

    assert np.allclose(original_preds, loaded_preds, atol=1e-9)
    assert np.all(loaded_preds >= 0.0)


def test_monitoring_distinguishes_stable_vs_drifted_batches(prepared_data: None, tmp_path: Path) -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    ref_df = pd.read_csv(REFERENCE_TEST_PATH)
    stable_df = pd.read_csv(NEW_STABLE_BATCH_PATH)
    drifted_df = pd.read_csv(NEW_DRIFTED_BATCH_PATH)

    model = BikeDemandModel()
    model.fit(train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN])

    stable_eval = evaluate_batch_against_reference(
        model, ref_df, stable_df, batch_name="stable"
    )
    drifted_eval = evaluate_batch_against_reference(
        model, ref_df, drifted_df, batch_name="drifted"
    )

    assert stable_eval["status"] == "HEALTHY"
    assert stable_eval["retraining_required"] is False
    assert stable_eval["breached_rules"] == []

    assert drifted_eval["status"] == "RETRAINING_REQUIRED"
    assert drifted_eval["retraining_required"] is True
    assert len(drifted_eval["breached_rules"]) >= 1
    assert drifted_eval["drift_summary"]["max_feature_psi"] >= 0.25


def test_fastapi_endpoints_and_retraining_flow(prepared_data: None, tmp_path: Path) -> None:
    # Backup existing artifacts so running tests preserves clean initial v1 state
    backup_dir = tmp_path / "backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    tracked_files = [
        (MODEL_PATH, backup_dir / "model.joblib"),
        (REGISTRY_PATH, backup_dir / "model_registry.json"),
        (MONITORING_REPORT_PATH, backup_dir / "monitoring_report.json"),
    ]
    for src_file, dst_file in tracked_files:
        if src_file.exists():
            shutil.copy2(src_file, dst_file)
    existing_archives = set(ARCHIVE_DIR.glob("*.joblib")) if ARCHIVE_DIR.exists() else set()

    try:
        train_and_register(retrain=False, reason="pytest_initial")

        from src.api import app

        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["model_loaded"] is True

            ui = client.get("/")
            assert ui.status_code == 200
            assert "Bike Sharing Demand" in ui.text

            info = client.get("/model-info")
            assert info.status_code == 200
            assert info.json()["active_version"] >= 1

            sample = {
                "season": 2,
                "yr": 0,
                "mnth": 6,
                "hr": 17,
                "holiday": 0,
                "weekday": 2,
                "workingday": 1,
                "weathersit": 1,
                "temp": 0.68,
                "atemp": 0.64,
                "hum": 0.52,
                "windspeed": 0.19,
            }
            pred_resp = client.post("/predict", json=sample)
            assert pred_resp.status_code == 200
            pred_data = pred_resp.json()
            assert pred_data["predicted_rentals"] > 100.0
            assert pred_data["predicted_rentals_rounded"] == round(pred_data["predicted_rentals"])

            batch_resp = client.post("/predict/batch", json={"records": [sample, sample]})
            assert batch_resp.status_code == 200
            assert batch_resp.json()["count"] == 2

            mon_resp = client.get("/monitoring/report?refresh=true")
            assert mon_resp.status_code == 200
            mon_data = mon_resp.json()
            assert mon_data["overall_status"] == "RETRAINING_REQUIRED"
            assert mon_data["retraining_required"] is True

            retrain_resp = client.post("/retrain")
            assert retrain_resp.status_code == 200
            retrain_data = retrain_resp.json()
            assert retrain_data["new_version"] > pred_data["model_version"]
            assert retrain_data["new_regime_holdout_metrics"]["r2"] > 0.85
    finally:
        for src_file, dst_file in tracked_files:
            if dst_file.exists():
                shutil.copy2(dst_file, src_file)
        if ARCHIVE_DIR.exists():
            for arc in ARCHIVE_DIR.glob("*.joblib"):
                if arc not in existing_archives:
                    arc.unlink()
