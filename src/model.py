"""Machine learning model definition, feature engineering, and joblib persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute standard regression evaluation metrics and prediction bias."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    residuals = yp - yt
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    median_ae = float(np.median(np.abs(residuals)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    non_zero = yt > 0
    mape = (
        float(np.mean(np.abs(residuals[non_zero]) / yt[non_zero]) * 100.0)
        if np.any(non_zero)
        else 0.0
    )
    mean_bias = float(np.mean(residuals))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "median_ae": round(median_ae, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 4),
        "mean_bias": round(mean_bias, 4),
        "n_samples": int(len(yt)),
    }


class BikeDemandModel:
    """Non-linear hourly bike demand regressor using engineered harmonics,
    Random Fourier Features, and SVD-tuned Ridge Cross-Validation.

    Designed for clean serialization via joblib without external C-extension issues.
    """

    def __init__(
        self,
        n_rff_components: int = 700,
        rff_gamma: float = 0.25,
        alphas: Iterable[float] = (0.05, 0.25, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0),
        random_state: int = 42,
    ) -> None:
        self.n_rff_components = n_rff_components
        self.rff_gamma = rff_gamma
        self.alphas = tuple(float(a) for a in alphas)
        self.random_state = random_state

        self.feature_columns_: list[str] = list(FEATURE_COLUMNS)
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_scale_: np.ndarray | None = None
        self.rff_weights_: np.ndarray | None = None
        self.rff_offsets_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.best_alpha_: float = 1.0
        self.cv_gcv_scores_: dict[str, float] = {}
        self.is_fitted_: bool = False

    @staticmethod
    def _coerce_dataframe(X: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input features: {missing}")
        return df[FEATURE_COLUMNS]

    def _engineer_features(self, X: pd.DataFrame) -> np.ndarray:
        """Transform raw calendar and weather inputs into domain-informed features."""
        hr = X["hr"].to_numpy(dtype=float)
        mnth = X["mnth"].to_numpy(dtype=float)
        weekday = X["weekday"].to_numpy(dtype=float)
        workingday = X["workingday"].to_numpy(dtype=float)
        temp = X["temp"].to_numpy(dtype=float)
        atemp = X["atemp"].to_numpy(dtype=float)
        hum = X["hum"].to_numpy(dtype=float)
        windspeed = X["windspeed"].to_numpy(dtype=float)

        cols: list[np.ndarray] = []

        # Hour-of-day Fourier harmonics and workday commute interaction terms
        for k in (1, 2, 3, 4):
            sin_hr = np.sin(2.0 * np.pi * k * hr / 24.0)
            cos_hr = np.cos(2.0 * np.pi * k * hr / 24.0)
            cols.extend([sin_hr, cos_hr, workingday * sin_hr, workingday * cos_hr])

        # Month-of-year seasonality harmonics
        for k in (1, 2):
            cols.append(np.sin(2.0 * np.pi * k * mnth / 12.0))
            cols.append(np.cos(2.0 * np.pi * k * mnth / 12.0))

        # Day-of-week harmonics
        cols.append(np.sin(2.0 * np.pi * weekday / 7.0))
        cols.append(np.cos(2.0 * np.pi * weekday / 7.0))

        # Categorical one-hot indicators
        season = X["season"].to_numpy(dtype=int)
        for s in (1, 2, 3, 4):
            cols.append((season == s).astype(float))

        weathersit = X["weathersit"].to_numpy(dtype=int)
        for w in (1, 2, 3, 4):
            cols.append((weathersit == w).astype(float))

        # Core continuous & binary predictors plus thermal-humidity interaction
        cols.extend(
            [
                X["yr"].to_numpy(dtype=float),
                X["holiday"].to_numpy(dtype=float),
                workingday,
                temp,
                atemp,
                hum,
                windspeed,
                temp * (1.0 - hum),
            ]
        )

        return np.column_stack(cols)

    def _transform_rff(self, X_scaled: np.ndarray) -> np.ndarray:
        """Project standardized features onto Random Fourier basis concatenated with linear terms."""
        if self.rff_weights_ is None or self.rff_offsets_ is None:
            raise RuntimeError("Model RFF parameters are not initialized.")
        projection = X_scaled @ self.rff_weights_ + self.rff_offsets_
        rff_features = np.sqrt(2.0 / self.n_rff_components) * np.cos(projection)
        return np.hstack([X_scaled, rff_features])

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "BikeDemandModel":
        """Fit the model on log1p-transformed targets using SVD Generalized Cross-Validation."""
        df = self._coerce_dataframe(X)
        y_arr = np.asarray(y, dtype=float)
        if np.any(y_arr < 0):
            raise ValueError("Target values must be non-negative bike counts.")

        X_eng = self._engineer_features(df)
        self.scaler_mean_ = np.mean(X_eng, axis=0)
        raw_std = np.std(X_eng, axis=0)
        # Keep zero-variance features (such as yr=0 in 2011) centered at 0.0 safely
        self.scaler_scale_ = np.where(raw_std < 1e-8, 1.0, raw_std)
        X_scaled = (X_eng - self.scaler_mean_) / self.scaler_scale_

        rng = np.random.default_rng(self.random_state)
        self.rff_weights_ = rng.normal(
            loc=0.0,
            scale=self.rff_gamma,
            size=(X_scaled.shape[1], self.n_rff_components),
        )
        self.rff_offsets_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_rff_components)

        Z = self._transform_rff(X_scaled)
        y_log = np.log1p(y_arr)

        z_mean = np.mean(Z, axis=0)
        y_mean = float(np.mean(y_log))
        Zc = Z - z_mean
        yc = y_log - y_mean

        # Single SVD factorization enables exact GCV evaluation across all candidate alphas
        U, s, Vt = np.linalg.svd(Zc, full_matrices=False)
        uty = U.T @ yc
        n_samples = Zc.shape[0]

        best_alpha = self.alphas[0]
        best_gcv = float("inf")
        cv_scores: dict[str, float] = {}

        for alpha in self.alphas:
            denom = s ** 2 + alpha
            shrinkage = (s ** 2) / denom
            df_eff = float(np.sum(shrinkage))
            y_hat_c = U @ (shrinkage * uty)
            rss = float(np.sum((yc - y_hat_c) ** 2))
            gcv = rss / ((1.0 - df_eff / n_samples) ** 2)
            cv_scores[str(alpha)] = round(gcv, 6)
            if gcv < best_gcv:
                best_gcv = gcv
                best_alpha = alpha

        self.best_alpha_ = float(best_alpha)
        self.cv_gcv_scores_ = cv_scores

        # Recover optimal Ridge weights from SVD components
        ridge_diag = s / (s ** 2 + self.best_alpha_)
        self.coef_ = Vt.T @ (ridge_diag * uty)
        self.intercept_ = float(y_mean - z_mean @ self.coef_)
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame | list[dict[str, Any]]) -> np.ndarray:
        """Predict non-negative hourly bike rental counts."""
        if not self.is_fitted_ or self.coef_ is None:
            raise RuntimeError("BikeDemandModel must be fitted before calling predict().")

        df = self._coerce_dataframe(X)
        X_eng = self._engineer_features(df)
        X_scaled = (X_eng - self.scaler_mean_) / self.scaler_scale_
        Z = self._transform_rff(X_scaled)
        y_log_pred = Z @ self.coef_ + self.intercept_
        # Guard against extreme extrapolation before inverting log1p
        y_log_pred = np.clip(y_log_pred, -1.0, 8.5)
        return np.expm1(y_log_pred).clip(min=0.0)


def save_model(model: BikeDemandModel, path: Path = MODEL_PATH) -> Path:
    """Serialize trained model to disk using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: Path = MODEL_PATH) -> BikeDemandModel:
    """Load serialized model from disk using joblib."""
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found at {path}. Run training first.")
    model = joblib.load(path)
    if not isinstance(model, BikeDemandModel):
        raise TypeError(f"Loaded artifact at {path} is not a BikeDemandModel instance.")
    return model
