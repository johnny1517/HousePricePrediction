"""Train and persist the House Price Prediction ML model.

- Reads `sample_dataset.xlsx` from the project root.
- Trains a regression model.
- Saves `model.pkl` into the project root.

app.py expects the following feature order at prediction time:
  [area, bedrooms, bathrooms, floors, parking, location, year_built]

NOTE about this repo's sample dataset:
sample_dataset.xlsx currently only contains: [area, bedrooms, bathrooms, price]
So this trainer fills missing app features with 0 during training.
"""

from __future__ import annotations

import os
import sys
from typing import List

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_DIR, "sample_dataset.xlsx")
MODEL_PATH = os.path.join(PROJECT_DIR, "model.pkl")

# Feature columns expected by app.py during prediction.
FEATURE_ORDER: List[str] = [
    "area",
    "bedrooms",
    "bathrooms",
    "floors",
    "parking",
    "location",
    "year_built",
]

# Map Excel column names -> canonical feature names.
FEATURE_MAP = {
    "area": ["area", "Area"],
    "bedrooms": ["bedrooms", "Bedrooms"],
    "bathrooms": ["bathrooms", "Bathrooms"],
    # Remaining may not exist in the sample dataset.
    "floors": ["floors", "Floors"],
    "parking": ["parking", "Parking", "parking_spaces"],
    "location": ["location", "Location", "city", "City"],
    "year_built": ["year_built", "Year Built", "year_built(yrs)", "Year"],
}


def _pick_column(df: pd.DataFrame, candidates: List[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_and_prepare_dataframe() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Place sample_dataset.xlsx in the project root."
        )

    df = pd.read_excel(DATA_PATH)

    # Target/price column inference
    target_candidates = ["price", "Price", "predicted_price", "Predicted Price", "target"]
    target_col = _pick_column(df, target_candidates)
    if target_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        target_col = numeric_cols[-1] if numeric_cols else None

    if target_col is None:
        raise ValueError(
            "Could not infer target/price column in sample_dataset.xlsx. "
            "Add a column named like 'price' or update train_model.py."
        )

    picked: dict[str, str] = {}
    for feat, cols in FEATURE_MAP.items():
        c = _pick_column(df, cols)
        if c is not None:
            picked[feat] = c

    # Build canonical feature frame; fill missing features with 0.
    out = pd.DataFrame({feat: df[col] for feat, col in picked.items()})
    for feat in FEATURE_ORDER:
        if feat not in out.columns:
            out[feat] = 0

    out["target_price"] = df[target_col]
    return out


def main() -> None:
    df = load_and_prepare_dataframe()

    X = df[FEATURE_ORDER].copy()
    y = df["target_price"].copy()

    # Coerce numeric-ish columns to numeric.
    for c in FEATURE_ORDER:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2,
    )

    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Validation MAE: {mae:.2f}")
    print(f"Validation R^2:  {r2:.4f}")

    bundle = {
        "model": pipe,
        "feature_order": FEATURE_ORDER,
    }

    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        raise

