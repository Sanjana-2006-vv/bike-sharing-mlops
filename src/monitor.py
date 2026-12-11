"""Model monitoring engine comparing original test performance against new data batches."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (
    CONTINUOUS_FEATURES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    MONITORING_REPORT_PATH,
    NEW_DRIFTED_BATCH_PATH,
    NEW_STABLE_BATCH_PATH,
    REFERENCE_TEST_PATH,
    TARGET_COLUMN,
    THRESHOLDS,
    MonitoringThresholds,
    ensure_directories,
)
from src.model import BikeDemandModel, compute_regression_metrics, load_model
from src.train import load_registry


def compute_psi(
    reference_values: np.ndarray,
    current_values: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    ref = np.asarray(reference_values, dtype=float)
    cur = np.asarray(current_values, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Constant feature in reference (e.g. yr=0 in 2011 vs yr=1 in 2012)
    if np.std(ref) < 1e-8:
        ref_val = float(ref[0])
        frac_same = float(np.mean(np.isclose(cur, ref_val)))
        if frac_same > 0.999:
            return 0.0
        eps = 1e-4
        p_ref = np.array([1.0 - eps, eps])
        p_cur = np.array([max(frac_same, eps), max(1.0 - frac_same, eps)])
        p_cur = p_cur / np.sum(p_cur)
        return round(float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref))), 4)

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    interior = np.unique(np.quantile(ref, quantiles)[1:-1])
    if len(interior) < 1:
        return 0.0

    edges = [-np.inf, *interior.tolist(), np.inf]
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_prop = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_prop = np.clip(cur_counts / max(len(cur), 1), eps, None)
    ref_prop = ref_prop / np.sum(ref_prop)
    cur_prop = cur_prop / np.sum(cur_prop)

    psi = float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))
    return round(psi, 4)


def compute_drift_metrics(
    ref_df: pd.DataFrame,
    new_df: pd.DataFrame,
    thresholds: MonitoringThresholds = THRESHOLDS,
) -> dict[str, Any]:
    """Compute feature-wise and target-wise PSI and KS drift statistics."""
    monitored_cols = CONTINUOUS_FEATURES + ["yr", "season", "weathersit", TARGET_COLUMN]
    feature_drift: dict[str, dict[str, Any]] = {}
    psi_values: list[float] = []

    for col in monitored_cols:
        ref_arr = ref_df[col].to_numpy(dtype=float)
        new_arr = new_df[col].to_numpy(dtype=float)
        psi = compute_psi(ref_arr, new_arr)
        ks_res = ks_2samp(ref_arr, new_arr)
        ref_mean = float(np.mean(ref_arr))
        new_mean = float(np.mean(new_arr))
        ref_std = float(np.std(ref_arr))
        mean_shift_z = (new_mean - ref_mean) / ref_std if ref_std > 1e-8 else (new_mean - ref_mean)

        if col != TARGET_COLUMN:
            psi_values.append(psi)

        if psi >= thresholds.psi_critical_threshold:
            drift_level = "CRITICAL"
        elif psi >= thresholds.psi_warning_threshold or ks_res.pvalue < thresholds.ks_pvalue_threshold:
            drift_level = "MODERATE"
        else:
            drift_level = "STABLE"

        feature_drift[col] = {
            "psi": psi,
            "ks_statistic": round(float(ks_res.statistic), 4),
            "ks_pvalue": float(f"{ks_res.pvalue:.3e}"),
            "ref_mean": round(ref_mean, 4),
            "new_mean": round(new_mean, 4),
            "mean_shift_z": round(float(mean_shift_z), 4),
            "drift_level": drift_level,
        }

    max_feature_psi = max(psi_values) if psi_values else 0.0
    drifted_features = [
        col
        for col, info in feature_drift.items()
        if col != TARGET_COLUMN and info["drift_level"] in ("MODERATE", "CRITICAL")
    ]
    return {
        "max_feature_psi": round(max_feature_psi, 4),
        "drifted_feature_count": len(drifted_features),
        "drifted_features": drifted_features,
        "target_drift": feature_drift[TARGET_COLUMN],
        "features": {k: v for k, v in feature_drift.items() if k != TARGET_COLUMN},
    }


def evaluate_batch_against_reference(
    model: BikeDemandModel,
    ref_df: pd.DataFrame,
    new_df: pd.DataFrame,
    batch_name: str,
    thresholds: MonitoringThresholds = THRESHOLDS,
) -> dict[str, Any]:
    """Compare model performance on reference test set vs newly collected batch and evaluate thresholds."""
    ref_preds = model.predict(ref_df[FEATURE_COLUMNS])
    new_preds = model.predict(new_df[FEATURE_COLUMNS])

    ref_y = ref_df[TARGET_COLUMN].to_numpy(dtype=float)
    new_y = new_df[TARGET_COLUMN].to_numpy(dtype=float)

    ref_metrics = compute_regression_metrics(ref_y, ref_preds)
    new_metrics = compute_regression_metrics(new_y, new_preds)

    rmse_rel_change = (
        (new_metrics["rmse"] - ref_metrics["rmse"]) / ref_metrics["rmse"]
        if ref_metrics["rmse"] > 0
        else 0.0
    )
    mae_rel_change = (
        (new_metrics["mae"] - ref_metrics["mae"]) / ref_metrics["mae"]
        if ref_metrics["mae"] > 0
        else 0.0
    )
    r2_delta = new_metrics["r2"] - ref_metrics["r2"]
    bias_shift = new_metrics["mean_bias"] - ref_metrics["mean_bias"]
    ref_target_mean = float(np.mean(ref_y))
    abs_bias_ratio = abs(new_metrics["mean_bias"]) / ref_target_mean if ref_target_mean > 0 else 0.0

    drift = compute_drift_metrics(ref_df, new_df, thresholds=thresholds)

    # Check explicit retraining conditions
    breached_rules: list[dict[str, Any]] = []
    if rmse_rel_change > thresholds.max_rmse_relative_increase:
        breached_rules.append(
            {
                "rule": "max_rmse_relative_increase",
                "threshold": f"+{thresholds.max_rmse_relative_increase * 100:.0f}%",
                "observed": f"{rmse_rel_change * 100:+.1f}%",
                "detail": f"RMSE increased from {ref_metrics['rmse']:.2f} to {new_metrics['rmse']:.2f}.",
            }
        )
    if mae_rel_change > thresholds.max_mae_relative_increase:
        breached_rules.append(
            {
                "rule": "max_mae_relative_increase",
                "threshold": f"+{thresholds.max_mae_relative_increase * 100:.0f}%",
                "observed": f"{mae_rel_change * 100:+.1f}%",
                "detail": f"MAE increased from {ref_metrics['mae']:.2f} to {new_metrics['mae']:.2f}.",
            }
        )
    if new_metrics["r2"] < thresholds.min_r2_score:
        breached_rules.append(
            {
                "rule": "min_r2_score",
                "threshold": f">= {thresholds.min_r2_score:.2f}",
                "observed": f"{new_metrics['r2']:.4f}",
                "detail": f"R^2 fell below minimum floor of {thresholds.min_r2_score:.2f}.",
            }
        )
    if r2_delta < -thresholds.max_r2_drop:
        breached_rules.append(
            {
                "rule": "max_r2_drop",
                "threshold": f">= -{thresholds.max_r2_drop:.2f}",
                "observed": f"{r2_delta:+.4f}",
                "detail": f"R^2 dropped by {abs(r2_delta):.4f} compared to reference test set.",
            }
        )
    if abs_bias_ratio > thresholds.max_abs_bias_ratio:
        breached_rules.append(
            {
                "rule": "max_abs_bias_ratio",
                "threshold": f"<= {thresholds.max_abs_bias_ratio * 100:.0f}%",
                "observed": f"{abs_bias_ratio * 100:.1f}%",
                "detail": f"Mean residual bias ({new_metrics['mean_bias']:+.2f} rentals) exceeds 20% of baseline demand.",
            }
        )

    retraining_required = len(breached_rules) > 0
    if retraining_required:
        status = "RETRAINING_REQUIRED"
        recommendation = (
            "Performance degradation thresholds breached. Trigger retraining on combined "
            "historical and newly collected labeled data, validate, and promote new model version."
        )
    elif drift["max_feature_psi"] >= thresholds.psi_warning_threshold:
        status = "WARNING"
        recommendation = (
            "Moderate input distribution drift detected, but predictive accuracy remains within "
            "acceptable bounds. Continue monitoring closely."
        )
    else:
        status = "HEALTHY"
        recommendation = "Model performance and data distributions are stable. No retraining needed."

    return {
        "batch_name": batch_name,
        "status": status,
        "retraining_required": retraining_required,
        "recommendation": recommendation,
        "reference_metrics": ref_metrics,
        "new_batch_metrics": new_metrics,
        "performance_changes": {
            "rmse_delta": round(new_metrics["rmse"] - ref_metrics["rmse"], 4),
            "rmse_relative_change_pct": round(rmse_rel_change * 100.0, 2),
            "mae_delta": round(new_metrics["mae"] - ref_metrics["mae"], 4),
            "mae_relative_change_pct": round(mae_rel_change * 100.0, 2),
            "r2_delta": round(r2_delta, 4),
            "bias_shift": round(bias_shift, 4),
            "abs_bias_ratio_pct": round(abs_bias_ratio * 100.0, 2),
        },
        "breached_rules": breached_rules,
        "drift_summary": drift,
    }


def run_monitoring(
    batches: dict[str, Path] | None = None,
    model_path: Path = MODEL_PATH,
    save_report: bool = True,
) -> dict[str, Any]:
    """Run end-to-end model monitoring comparing original test data with new batches."""
    ensure_directories()
    if not REFERENCE_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Reference test dataset missing at {REFERENCE_TEST_PATH}. Run training pipeline first."
        )

    model = load_model(model_path)
    registry = load_registry()
    ref_df = pd.read_csv(REFERENCE_TEST_PATH)

    if batches is None:
        batches = {
            "new_stable_batch (2011 Holdout)": NEW_STABLE_BATCH_PATH,
            "new_drifted_batch (2012 Expansion)": NEW_DRIFTED_BATCH_PATH,
        }

    evaluations: list[dict[str, Any]] = []
    for name, path in batches.items():
        if path.exists():
            new_df = pd.read_csv(path)
            evaluations.append(
                evaluate_batch_against_reference(model, ref_df, new_df, batch_name=name)
            )

    any_retrain = any(e["retraining_required"] for e in evaluations)
    overall_status = (
        "RETRAINING_REQUIRED"
        if any_retrain
        else ("WARNING" if any(e["status"] == "WARNING" for e in evaluations) else "HEALTHY")
    )

    ref_preds = model.predict(ref_df[FEATURE_COLUMNS])
    ref_baseline = compute_regression_metrics(ref_df[TARGET_COLUMN], ref_preds)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "active_model_version": registry.get("active_version", 1),
        "overall_status": overall_status,
        "retraining_required": any_retrain,
        "thresholds": asdict(THRESHOLDS),
        "reference_dataset": {
            "path": str(REFERENCE_TEST_PATH),
            "metrics": ref_baseline,
        },
        "batch_evaluations": evaluations,
    }

    if save_report:
        MONITORING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model performance and drift on new data.")
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Optional path to a specific labeled CSV batch to compare against reference test.",
    )
    args = parser.parse_args()

    batches = {args.batch.name: args.batch} if args.batch is not None else None
    report = run_monitoring(batches=batches, save_report=True)
    print(f"Monitoring Status: {report['overall_status']} (Model v{report['active_model_version']})")
    print("Reference Test Metrics:", report["reference_dataset"]["metrics"])
    for ev in report["batch_evaluations"]:
        print(
            f"- {ev['batch_name']}: status={ev['status']}, "
            f"RMSE={ev['new_batch_metrics']['rmse']} ({ev['performance_changes']['rmse_relative_change_pct']:+.1f}%), "
            f"R2={ev['new_batch_metrics']['r2']} ({ev['performance_changes']['r2_delta']:+.4f}), "
            f"max_PSI={ev['drift_summary']['max_feature_psi']}"
        )
        for rule in ev["breached_rules"]:
            print(f"    BREACH [{rule['rule']}]: {rule['detail']}")


if __name__ == "__main__":
    main()
