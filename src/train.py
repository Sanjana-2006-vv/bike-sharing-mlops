"""Training and retraining pipeline with model versioning and reference profiling."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ARCHIVE_DIR,
    CONTINUOUS_FEATURES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NEW_DRIFTED_BATCH_PATH,
    NEW_DRIFTED_HOLDOUT_PATH,
    NEW_STABLE_BATCH_PATH,
    REFERENCE_TEST_PATH,
    REGISTRY_PATH,
    TARGET_COLUMN,
    TRAIN_PATH,
    ensure_directories,
)
from src.data_pipeline import prepare_datasets
from src.model import BikeDemandModel, compute_regression_metrics, save_model


def _compute_distribution_profile(
    df: pd.DataFrame,
    columns: list[str],
    n_bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Compute reference summary statistics and quantile bin proportions for drift tracking."""
    profile: dict[str, dict[str, Any]] = {}
    for col in columns:
        series = df[col].dropna().to_numpy(dtype=float)
        stats: dict[str, Any] = {
            "mean": round(float(np.mean(series)), 6),
            "std": round(float(np.std(series)), 6),
            "min": round(float(np.min(series)), 6),
            "max": round(float(np.max(series)), 6),
            "median": round(float(np.median(series)), 6),
        }
        # Build decile edges from unique interior quantiles for PSI calculation
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        raw_edges = np.quantile(series, quantiles)
        interior = np.unique(raw_edges[1:-1])
        if len(interior) >= 2:
            edges = [-np.inf, *interior.tolist(), np.inf]
            counts, _ = np.histogram(series, bins=edges)
            proportions = (counts / max(len(series), 1)).tolist()
            stats["bin_edges"] = [None if np.isinf(e) else float(e) for e in edges]
            stats["expected_proportions"] = [float(p) for p in proportions]
        else:
            stats["bin_edges"] = []
            stats["expected_proportions"] = []
        profile[col] = stats
    return profile


def load_registry() -> dict[str, Any]:
    """Load existing model registry or initialize an empty one."""
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {"active_version": 0, "active_model": None, "history": []}


def train_and_register(
    retrain: bool = False,
    reason: str = "initial_training",
) -> dict[str, Any]:
    """Train BikeDemandModel, save via joblib, archive previous version, and update registry."""
    ensure_directories()
    prepare_datasets(force=False)

    train_df = pd.read_csv(TRAIN_PATH)
    ref_test_df = pd.read_csv(REFERENCE_TEST_PATH)

    if retrain:
        reason = "retraining_after_drift_detection" if reason == "initial_training" else reason
        extra_frames = [train_df]
        for batch_path in (NEW_STABLE_BATCH_PATH, NEW_DRIFTED_BATCH_PATH):
            if batch_path.exists():
                extra_frames.append(pd.read_csv(batch_path))
        train_df = pd.concat(extra_frames, ignore_index=True)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_ref_test = ref_test_df[FEATURE_COLUMNS]
    y_ref_test = ref_test_df[TARGET_COLUMN]

    model = BikeDemandModel()
    model.fit(X_train, y_train)

    train_metrics = compute_regression_metrics(y_train, model.predict(X_train))
    ref_test_metrics = compute_regression_metrics(y_ref_test, model.predict(X_ref_test))

    extra_eval: dict[str, Any] = {}
    if NEW_DRIFTED_HOLDOUT_PATH.exists():
        holdout_2012 = pd.read_csv(NEW_DRIFTED_HOLDOUT_PATH)
        extra_eval["new_regime_holdout_metrics"] = compute_regression_metrics(
            holdout_2012[TARGET_COLUMN],
            model.predict(holdout_2012[FEATURE_COLUMNS]),
        )

    registry = load_registry()
    prev_version = int(registry.get("active_version", 0))
    if MODEL_PATH.exists() and prev_version > 0:
        archive_path = ARCHIVE_DIR / f"model_v{prev_version}.joblib"
        shutil.copy2(MODEL_PATH, archive_path)

    new_version = prev_version + 1
    save_model(model, MODEL_PATH)

    # Profile reference test features + target distribution for drift detection
    profile_cols = CONTINUOUS_FEATURES + ["yr", "season", "weathersit", TARGET_COLUMN]
    reference_profile = _compute_distribution_profile(ref_test_df, profile_cols)

    entry: dict[str, Any] = {
        "version": new_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "model_type": "BikeDemandModel (Harmonics + RandomFourierFeatures + SVD RidgeCV)",
        "best_alpha": model.best_alpha_,
        "n_rff_components": model.n_rff_components,
        "train_samples": int(len(train_df)),
        "reference_test_samples": int(len(ref_test_df)),
        "train_metrics": train_metrics,
        "reference_test_metrics": ref_test_metrics,
        **extra_eval,
        "model_path": str(MODEL_PATH),
        "reference_profile": reference_profile,
    }

    history = list(registry.get("history", []))
    history_summary = {k: v for k, v in entry.items() if k != "reference_profile"}
    history.append(history_summary)

    updated_registry = {
        "active_version": new_version,
        "active_model": entry,
        "history": history,
    }
    REGISTRY_PATH.write_text(json.dumps(updated_registry, indent=2), encoding="utf-8")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and version the BikeDemandModel.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain on historical data combined with newly collected labeled batches.",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="initial_training",
        help="Audit reason recorded in model_registry.json.",
    )
    args = parser.parse_args()
    result = train_and_register(retrain=args.retrain, reason=args.reason)
    print(f"Saved model v{result['version']} to {result['model_path']}")
    print("Train metrics:", result["train_metrics"])
    print("Reference test metrics:", result["reference_test_metrics"])
    if "new_regime_holdout_metrics" in result:
        print("2012 holdout metrics:", result["new_regime_holdout_metrics"])


if __name__ == "__main__":
    main()
