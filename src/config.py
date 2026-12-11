"""Central configuration, feature schema, and monitoring thresholds."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "hour.csv"
PROCESSED_DIR = DATA_DIR / "processed"
BATCHES_DIR = DATA_DIR / "batches"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
REFERENCE_TEST_PATH = PROCESSED_DIR / "reference_test.csv"

NEW_STABLE_BATCH_PATH = BATCHES_DIR / "new_stable_batch.csv"
NEW_DRIFTED_BATCH_PATH = BATCHES_DIR / "new_drifted_batch.csv"
NEW_DRIFTED_HOLDOUT_PATH = BATCHES_DIR / "new_drifted_holdout.csv"
NEW_INFERENCE_SAMPLES_PATH = BATCHES_DIR / "new_inference_samples.csv"

MODELS_DIR = PROJECT_ROOT / "models"
ARCHIVE_DIR = MODELS_DIR / "archive"
MODEL_PATH = MODELS_DIR / "model.joblib"
REGISTRY_PATH = MODELS_DIR / "model_registry.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
MONITORING_REPORT_PATH = REPORTS_DIR / "monitoring_report.json"

STATIC_DIR = Path(__file__).resolve().parent / "static"

TARGET_COLUMN = "cnt"

FEATURE_COLUMNS: List[str] = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

CONTINUOUS_FEATURES: List[str] = ["temp", "atemp", "hum", "windspeed", "hr", "mnth"]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "season": "Season (1=Spring, 2=Summer, 3=Fall, 4=Winter)",
    "yr": "Year indicator (0=2011 baseline, 1=2012+ expansion)",
    "mnth": "Month of year (1 to 12)",
    "hr": "Hour of day (0 to 23)",
    "holiday": "Public holiday indicator (0=No, 1=Yes)",
    "weekday": "Day of week (0=Sunday to 6=Saturday)",
    "workingday": "Working day indicator (1=Workday, 0=Weekend/Holiday)",
    "weathersit": "Weather condition (1=Clear, 2=Mist, 3=Light Rain/Snow, 4=Heavy Rain)",
    "temp": "Normalized temperature in Celsius (value / 41.0)",
    "atemp": "Normalized feeling temperature in Celsius (value / 50.0)",
    "hum": "Normalized humidity (value / 100.0)",
    "windspeed": "Normalized wind speed (value / 67.0)",
}


@dataclass(frozen=True)
class MonitoringThresholds:
    """Thresholds determining when model degradation or drift requires retraining."""

    max_rmse_relative_increase: float = 0.25  # +25% RMSE over reference test
    max_mae_relative_increase: float = 0.25   # +25% MAE over reference test
    min_r2_score: float = 0.75                # Minimum acceptable R^2
    max_r2_drop: float = 0.10                 # Max drop in R^2 from reference test
    max_abs_bias_ratio: float = 0.20          # |mean residual| / reference mean target
    psi_warning_threshold: float = 0.10       # Moderate feature distribution shift
    psi_critical_threshold: float = 0.25      # Severe feature distribution shift
    ks_pvalue_threshold: float = 0.001        # Significant KS distribution shift


THRESHOLDS = MonitoringThresholds()


def ensure_directories() -> None:
    """Create all project runtime directories if they do not exist."""
    for directory in (
        DATA_DIR / "raw",
        PROCESSED_DIR,
        BATCHES_DIR,
        MODELS_DIR,
        ARCHIVE_DIR,
        REPORTS_DIR,
        STATIC_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
