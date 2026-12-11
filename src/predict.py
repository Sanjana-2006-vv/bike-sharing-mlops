"""Inference utility demonstrating joblib model loading and prediction on new data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH, NEW_INFERENCE_SAMPLES_PATH
from src.model import load_model


def predict_records(
    records: list[dict[str, Any]],
    model_path: Path = MODEL_PATH,
) -> list[dict[str, Any]]:
    """Load the saved joblib model and generate predictions for a list of feature dicts."""
    model = load_model(model_path)
    df = pd.DataFrame(records)[FEATURE_COLUMNS]
    preds = model.predict(df)

    results: list[dict[str, Any]] = []
    for record, pred in zip(records, preds):
        results.append(
            {
                "input": record,
                "predicted_rentals": round(float(pred), 2),
                "predicted_rentals_rounded": int(round(float(pred))),
            }
        )
    return results


def predict_csv(
    input_csv: Path = NEW_INFERENCE_SAMPLES_PATH,
    output_csv: Path | None = None,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Load saved joblib model and score a CSV file of new input observations."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Inference input CSV not found at {input_csv}")
    model = load_model(model_path)
    df = pd.read_csv(input_csv)
    preds = model.predict(df[FEATURE_COLUMNS])

    scored = df.copy()
    scored["predicted_cnt"] = preds.round(2)
    scored["predicted_cnt_rounded"] = preds.round().astype(int)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(output_csv, index=False)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Run predictions using saved joblib model.")
    parser.add_argument(
        "--input",
        type=Path,
        default=NEW_INFERENCE_SAMPLES_PATH,
        help="Path to CSV containing new input features.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path for scored predictions.",
    )
    args = parser.parse_args()

    scored_df = predict_csv(input_csv=args.input, output_csv=args.output)
    preview = scored_df[["season", "yr", "mnth", "hr", "temp", "hum", "predicted_cnt_rounded"]].head(10)
    print(json.dumps({"rows_scored": len(scored_df), "preview": preview.to_dict(orient="records")}, indent=2))


if __name__ == "__main__":
    main()
