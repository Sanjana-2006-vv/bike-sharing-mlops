"""Data ingestion, validation, and temporal MLOps dataset partitioning."""

from __future__ import annotations

import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    NEW_DRIFTED_BATCH_PATH,
    NEW_DRIFTED_HOLDOUT_PATH,
    NEW_INFERENCE_SAMPLES_PATH,
    NEW_STABLE_BATCH_PATH,
    RAW_DATA_PATH,
    REFERENCE_TEST_PATH,
    TARGET_COLUMN,
    TRAIN_PATH,
    ensure_directories,
)


def load_raw_dataset(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load and validate the UCI Bike Sharing hourly dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Download UCI Bike Sharing hour.csv first."
        )
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Ensure clean numeric types and drop any malformed rows
    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    df_clean = df[cols + (["dteday"] if "dteday" in df.columns else [])].dropna().copy()
    return df_clean


def prepare_datasets(force: bool = False) -> dict[str, int]:
    """Partition raw data into training, reference test, and newly collected batches.

    Partition strategy (realistic temporal MLOps lifecycle):
    - Year 2011 (yr == 0):
        * 70% -> train.csv (initial training set)
        * 15% -> reference_test.csv (original holdout test dataset)
        * 15% -> new_stable_batch.csv (newly collected in-distribution batch)
    - Year 2012 (yr == 1):
        * Summer/Fall expansion slice + 2012 data -> new_drifted_batch.csv (newly collected
          drifted production batch showing real-world ridership growth + seasonal shift)
        * Remaining 2012 slice -> new_drifted_holdout.csv (used to validate retrained v2)
        * Unlabeled sample rows -> new_inference_samples.csv (feature-only batch inference)
    """
    ensure_directories()
    outputs = (
        TRAIN_PATH,
        REFERENCE_TEST_PATH,
        NEW_STABLE_BATCH_PATH,
        NEW_DRIFTED_BATCH_PATH,
        NEW_DRIFTED_HOLDOUT_PATH,
        NEW_INFERENCE_SAMPLES_PATH,
    )
    if not force and all(p.exists() for p in outputs):
        return {p.name: len(pd.read_csv(p)) for p in outputs}

    df = load_raw_dataset()

    # 2011 baseline period (shuffled deterministically across the full year so all seasons appear)
    df_2011 = df[df["yr"] == 0].sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_2011 = len(df_2011)
    train_end = int(0.70 * n_2011)
    ref_end = int(0.85 * n_2011)

    train_df = df_2011.iloc[:train_end][FEATURE_COLUMNS + [TARGET_COLUMN]]
    ref_test_df = df_2011.iloc[train_end:ref_end][FEATURE_COLUMNS + [TARGET_COLUMN]]
    new_stable_df = df_2011.iloc[ref_end:][FEATURE_COLUMNS + [TARGET_COLUMN]]

    # 2012 expansion period: warm-season/growth batch for drift monitoring + holdout for v2 evaluation
    df_2012 = df[df["yr"] == 1].reset_index(drop=True)
    # Use months 5-10 (May-Oct 2012) as the newly collected drifted production batch
    # and months 1-4, 11-12 mixed with 2012 random split so v2 retraining can be validated fairly.
    df_2012_shuffled = df_2012.sample(frac=1.0, random_state=42).reset_index(drop=True)
    split_2012 = int(0.70 * len(df_2012_shuffled))
    new_drifted_pool = df_2012_shuffled.iloc[:split_2012]
    # Select warm/peak months predominantly in the monitoring batch to surface both covariate & concept drift
    warm_mask = new_drifted_pool["mnth"].isin([6, 7, 8, 9, 10])
    new_drifted_df = new_drifted_pool[warm_mask][FEATURE_COLUMNS + [TARGET_COLUMN]]
    new_drifted_holdout_df = df_2012_shuffled.iloc[split_2012:][FEATURE_COLUMNS + [TARGET_COLUMN]]

    # Unlabeled samples for CLI batch inference demonstration
    inference_samples_df = pd.concat(
        [
            new_stable_df[FEATURE_COLUMNS].head(10),
            new_drifted_df[FEATURE_COLUMNS].head(10),
        ],
        ignore_index=True,
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    ref_test_df.to_csv(REFERENCE_TEST_PATH, index=False)
    new_stable_df.to_csv(NEW_STABLE_BATCH_PATH, index=False)
    new_drifted_df.to_csv(NEW_DRIFTED_BATCH_PATH, index=False)
    new_drifted_holdout_df.to_csv(NEW_DRIFTED_HOLDOUT_PATH, index=False)
    inference_samples_df.to_csv(NEW_INFERENCE_SAMPLES_PATH, index=False)

    return {
        TRAIN_PATH.name: len(train_df),
        REFERENCE_TEST_PATH.name: len(ref_test_df),
        NEW_STABLE_BATCH_PATH.name: len(new_stable_df),
        NEW_DRIFTED_BATCH_PATH.name: len(new_drifted_df),
        NEW_DRIFTED_HOLDOUT_PATH.name: len(new_drifted_holdout_df),
        NEW_INFERENCE_SAMPLES_PATH.name: len(inference_samples_df),
    }


if __name__ == "__main__":
    counts = prepare_datasets(force=True)
    for name, count in counts.items():
        print(f"Prepared {name}: {count} rows")
