"""Used Car Price Prediction using a Stacking Regressor Ensemble.

Provides data cleaning, feature engineering, preprocessing, model training
(Random Forest, Gradient Boosting, XGBoost + Ridge meta-regressor), evaluation,
feature importance extraction, and an end-to-end inference helper.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import pickle
from typing import Any

try:
    import joblib
except ImportError:  # pragma: no cover - fallback when joblib is not installed
    joblib = None

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - fallback when xgboost is not installed
    XGBRegressor = None

NUMERIC_UNIT_COLS = ["mileage", "engine", "max_power"]
LOW_CARDINALITY_CAT_COLS = ["seller_type", "fuel_type", "transmission_type"]
HIGH_CARDINALITY_CAT_COLS = ["brand", "model"]
BASE_NUMERIC_COLS = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
ENGINEERED_NUMERIC_COLS = ["km_per_year", "power_to_engine_ratio"]


def parse_numeric_value(value: Any) -> float:
    """Extract the leading numeric value from strings with units (e.g., '1197 CC', '82 bhp')."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = re.search(r"[-+]?\d*\.?\d+", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


class UsedCarFeatureCleaner(BaseEstimator, TransformerMixin):
    """Clean raw used car attributes and engineer domain features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "UsedCarFeatureCleaner":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Drop unnamed index columns if present
        unnamed_cols = [c for c in df.columns if str(c).lower().startswith("unnamed")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)

        # Ensure expected raw columns exist before cleaning/engineering
        for col in BASE_NUMERIC_COLS + LOW_CARDINALITY_CAT_COLS:
            if col not in df.columns:
                df[col] = np.nan

        # Backfill brand/model from car_name if either is missing
        if "car_name" in df.columns:
            car_names = df["car_name"].fillna("").astype(str).str.strip()
            if "brand" not in df.columns:
                df["brand"] = car_names.str.split().str[0]
            else:
                missing_brand = df["brand"].isna()
                df.loc[missing_brand, "brand"] = car_names.loc[missing_brand].str.split().str[0]

            if "model" not in df.columns:
                df["model"] = car_names.str.split().str[1:].str.join(" ")
            else:
                missing_model = df["model"].isna()
                df.loc[missing_model, "model"] = (
                    car_names.loc[missing_model].str.split().str[1:].str.join(" ")
                )

        # Parse numeric values from unit-formatted strings
        for col in NUMERIC_UNIT_COLS:
            if col in df.columns:
                df[col] = df[col].apply(parse_numeric_value)

        for col in ["vehicle_age", "km_driven", "seats"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Treat invalid 0-seat entries as missing so the imputer replaces them with median (5)
        if "seats" in df.columns:
            df.loc[df["seats"] <= 0, "seats"] = np.nan

        # Domain feature engineering
        age_safe = df["vehicle_age"].clip(lower=1)
        df["km_per_year"] = df["km_driven"] / age_safe
        engine_safe = df["engine"].replace(0, np.nan)
        df["power_to_engine_ratio"] = df["max_power"] / engine_safe

        return df


class OutOfFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Smoothed target encoder for high-cardinality categorical columns (brand, model)."""

    def __init__(self, cols: list[str] | None = None, smoothing: float = 10.0) -> None:
        self.cols = cols
        self.smoothing = smoothing

    def _to_dataframe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            cols = self.cols if self.cols is not None else list(X.columns)
            return X[cols].copy()
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        cols = self.cols if self.cols is not None else [f"col_{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols)

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "OutOfFoldTargetEncoder":
        df = self._to_dataframe(X)
        self.feature_cols_ = list(df.columns)
        self.global_mean_ = float(np.mean(y))
        self.encodings_: dict[str, dict[str, float]] = {}

        df["_target"] = np.asarray(y, dtype=float)
        for col in self.feature_cols_:
            df[col] = df[col].astype(str)
            stats = df.groupby(col)["_target"].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + self.smoothing * self.global_mean_) / (
                stats["count"] + self.smoothing
            )
            self.encodings_[col] = smooth.to_dict()

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = self._to_dataframe(X)
        out = pd.DataFrame(index=df.index)
        for col in self.feature_cols_:
            mapping = self.encodings_.get(col, {})
            out[f"{col}_encoded"] = (
                df[col].astype(str).map(mapping).fillna(self.global_mean_).astype(float)
            )
        return out.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = getattr(self, "feature_cols_", self.cols or [])
        return np.array([f"{col}_encoded" for col in cols])


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load CSV or Excel used car dataset, handling title rows in Excel exports."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    if file_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
        if "selling_price" not in df.columns:
            # Handle sheets where row 0 is a title banner and row 1 is the header
            df = pd.read_excel(file_path, header=1)
    else:
        df = pd.read_csv(file_path)

    unnamed_cols = [c for c in df.columns if str(c).lower().startswith("unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    return df


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for numerical scaling, OHE, and target encoding."""
    numeric_features = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    low_card_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    high_card_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_enc", OutOfFoldTargetEncoder(cols=HIGH_CARDINALITY_CAT_COLS, smoothing=10.0)),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat_low", low_card_pipeline, LOW_CARDINALITY_CAT_COLS),
            ("cat_high", high_card_pipeline, HIGH_CARDINALITY_CAT_COLS),
        ],
        remainder="drop",
    )


def build_stacking_pipeline(random_state: int = 42) -> Pipeline:
    """Assemble cleaning, preprocessing, and the Level-0/Level-1 StackingRegressor."""
    base_learners = [
        (
            "rf",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=18,
                min_samples_split=4,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "gbr",
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.08,
                max_depth=4,
                subsample=0.85,
                random_state=random_state,
            ),
        ),
        (
            "xgb",
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.06,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
            )
            if XGBRegressor is not None
            else HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.06,
                max_depth=6,
                l2_regularization=1.0,
                random_state=random_state,
            ),
        ),
    ]

    stacking_regressor = StackingRegressor(
        estimators=base_learners,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )

    return Pipeline(
        steps=[
            ("cleaner", UsedCarFeatureCleaner()),
            ("preprocessor", build_preprocessor()),
            ("regressor", stacking_regressor),
        ]
    )


def evaluate_regression(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def predict_car_price(
    car_records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    model_pipeline: Pipeline,
) -> np.ndarray:
    """Predict selling prices for one or more raw car attribute records."""
    if isinstance(car_records, dict):
        input_df = pd.DataFrame([car_records])
    elif isinstance(car_records, list):
        input_df = pd.DataFrame(car_records)
    else:
        input_df = car_records.copy()

    predictions = model_pipeline.predict(input_df)
    return np.clip(predictions, a_min=0.0, a_max=None)


def train_and_evaluate(
    data_path: str | Path,
    model_output_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, pd.DataFrame]:
    """Train base learners and stacking ensemble, print metrics, and optionally save model."""
    df = load_dataset(data_path)
    df = df.dropna(subset=["selling_price"]).copy()

    X = df.drop(columns=["selling_price"])
    y = df["selling_price"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_stacking_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    # Evaluate Level-0 base learners individually on the transformed test features
    cleaner = pipeline.named_steps["cleaner"]
    preprocessor = pipeline.named_steps["preprocessor"]
    stacker = pipeline.named_steps["regressor"]

    X_test_transformed = preprocessor.transform(cleaner.transform(X_test))

    results: list[dict[str, Any]] = []
    for name, est in stacker.named_estimators_.items():
        preds = est.predict(X_test_transformed)
        metrics = evaluate_regression(y_test, preds)
        results.append({"Model": name.upper(), **metrics})

    stack_preds = pipeline.predict(X_test)
    stack_metrics = evaluate_regression(y_test, stack_preds)
    results.append({"Model": "STACKING_ENSEMBLE", **stack_metrics})

    metrics_df = pd.DataFrame(results).sort_values("RMSE")

    if model_output_path is not None:
        output_path = Path(model_output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if joblib is not None:
            joblib.dump(pipeline, output_path)
        else:
            with output_path.open("wb") as f:
                pickle.dump(pipeline, f)

    return pipeline, metrics_df


def extract_feature_importances(model_pipeline: Pipeline, top_n: int = 10) -> pd.Series:
    """Extract top feature importances from the Random Forest Level-0 base learner."""
    feature_names = model_pipeline.named_steps["preprocessor"].get_feature_names_out()
    rf_model = model_pipeline.named_steps["regressor"].named_estimators_["rf"]
    return pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False).head(top_n)


def resolve_dataset_path(data_arg: str | None) -> Path:
    """Resolve explicit dataset path or auto-detect cardekho_imputated CSV/Excel."""
    if data_arg is not None:
        return Path(data_arg)
    for candidate in ("cardekho_imputated.csv", "cardekho_imputated.xlsx", "cardekho_imputated.xls"):
        p = Path(candidate)
        if p.exists():
            return p
    raise FileNotFoundError(
        "No dataset path provided and none of cardekho_imputated.csv/.xlsx/.xls were found."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Used Car Price Stacking Regressor.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to the used car CSV or Excel dataset (auto-detects cardekho_imputated.* if omitted).",
    )
    parser.add_argument(
        "--save-model",
        type=str,
        default="artifacts/stacking_car_price_model.joblib",
        help="Where to save the trained pipeline.",
    )
    args = parser.parse_args()

    data_path = resolve_dataset_path(args.data)
    pipeline, metrics_df = train_and_evaluate(data_path, model_output_path=args.save_model)
    print("\nModel Evaluation Summary:")
    print(metrics_df.to_string(index=False))

    print("\nTop 10 Feature Importances (Random Forest Base Learner):")
    print(extract_feature_importances(pipeline, top_n=10).to_string())

    sample_cars = [
        {
            "car_name": "Maruti Swift",
            "brand": "Maruti",
            "model": "Swift",
            "vehicle_age": 4,
            "km_driven": 35000,
            "seller_type": "Individual",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": "21.21 kmpl",
            "engine": "1197 CC",
            "max_power": "81.8 bhp",
            "seats": 5,
        },
        {
            "car_name": "BMW 5",
            "brand": "BMW",
            "model": "5",
            "vehicle_age": 5,
            "km_driven": 45000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": "18.12 kmpl",
            "engine": "1995 CC",
            "max_power": "190 bhp",
            "seats": 5,
        },
    ]
    preds = predict_car_price(sample_cars, pipeline)
    print("\nSample Predictions:")
    for car, price in zip(sample_cars, preds):
        print(f"  {car['car_name']} ({car['vehicle_age']} yrs, {car['fuel_type']}): INR {price:,.0f}")


if __name__ == "__main__":
    main()
