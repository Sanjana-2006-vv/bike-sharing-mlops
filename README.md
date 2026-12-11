# Bike Sharing Demand — End-to-End MLOps Pipeline

An end-to-end Machine Learning Operations (MLOps) pipeline built on the **UCI Bike Sharing Dataset** (`hour.csv`, 17,379 hourly records).

## Components

1. **Data Pipeline (`src/data_pipeline.py`)**: Partitions the real-world dataset chronologically into:
   - `data/processed/train.csv` (2011 training split)
   - `data/processed/reference_test.csv` (2011 original holdout test dataset)
   - `data/batches/new_stable_batch.csv` (2011 newly collected in-distribution batch)
   - `data/batches/new_drifted_batch.csv` (2012 warm-season expansion batch exhibiting real-world concept and covariate drift)
   - `data/batches/new_drifted_holdout.csv` (2012 holdout for validating retrained models)
2. **Model Training & `joblib` Persistence (`src/model.py`, `src/train.py`)**:
   - Trains `BikeDemandModel` (cyclical Fourier harmonics + interaction features + Random Fourier Features + SVD-based Ridge GCV) on `log1p(cnt)`.
   - Serializes the model with `joblib.dump` (`models/model.joblib`), archives previous versions (`models/archive/`), and tracks metrics & distribution baselines in `models/model_registry.json`.
3. **Inference CLI (`src/predict.py`)**: Loads `models/model.joblib` via `joblib.load` to score new feature observations or CSV files.
4. **FastAPI Service & Web UI (`src/api.py`, `src/static/index.html`)**:
   - `GET /` serves the interactive prediction and monitoring dashboard.
   - `POST /predict` and `POST /predict/batch` validate input features and return predictions using the `joblib`-loaded model.
   - `GET /monitoring/report` and `POST /retrain` run drift/performance checks and automated retraining.
5. **Model Monitoring & Retraining Thresholds (`src/monitor.py`)**:
   - Evaluates the active model on `reference_test.csv` vs. newly collected batches (`RMSE`, `MAE`, `R²`, `MAPE`, mean residual bias, PSI, and two-sample KS test).
   - Flags `RETRAINING_REQUIRED` when any threshold is breached (`RMSE` > +25%, `MAE` > +25%, `R²` < 0.75 or drop > 0.10, `|bias| / mean_y` > 20%).

## Quickstart

```powershell
# 1. Prepare datasets
py -3.14 -m src.data_pipeline

# 2. Train initial model (v1) and save via joblib
py -3.14 -m src.train

# 3. Run standalone joblib inference on new samples
py -3.14 -m src.predict

# 4. Run monitoring report (compares reference test vs stable & drifted batches)
py -3.14 -m src.monitor

# 5. Launch FastAPI web app & UI
py -3.14 -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# 6. Run test suite
py -3.14 -m pytest -v
```
