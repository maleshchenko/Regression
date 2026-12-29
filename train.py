#!/usr/bin/env python3
"""Train and save a regression predictor for the supplied tabular dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "target"
FORMULA_FEATURES = ("6", "7")
FORMULA_TOLERANCE = 1e-8


def parse_args() -> argparse.Namespace:
    """Parse training input, output, and validation options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv"),
                        help="Path to the labeled training CSV (default: train.csv)")
    parser.add_argument("--model-out", type=Path, default=Path("model.joblib"),
                        help="Path for the trained model artifact (default: model.joblib)")
    parser.add_argument("--validation-size", type=float, default=0.2,
                        help="Holdout fraction used for model selection (default: 0.2)")
    parser.add_argument("--random-state", type=int, default=42,
                        help="Seed for the holdout split and tree model (default: 42)")
    return parser.parse_args()


def formula_predictions(features: pd.DataFrame) -> np.ndarray:
    """Return the exact target relation confirmed during dataset exploration."""
    return np.square(features["6"].to_numpy(dtype=float)) + features["7"].to_numpy(dtype=float)


def validate_training_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Check the labeled CSV and return its features and target."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Training CSV must contain a '{TARGET_COLUMN}' column.")
    if data.columns.duplicated().any():
        raise ValueError("Training CSV contains duplicate column names.")

    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN]
    if features.empty:
        raise ValueError("Training CSV must contain at least one feature column.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All feature columns must be numeric.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Feature columns must not contain missing or infinite values.")
    if not pd.api.types.is_numeric_dtype(target.dtype) or not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError(f"'{TARGET_COLUMN}' must contain finite numeric values.")
    return features, target


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_size < 1:
        raise ValueError("--validation-size must be between 0 and 1.")

    data = pd.read_csv(args.train)
    features, target = validate_training_data(data)
    x_train, x_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=args.validation_size,
        random_state=args.random_state,
    )

    model_features = list(features.columns)
    formula_is_applicable = set(FORMULA_FEATURES).issubset(features.columns)
    if formula_is_applicable:
        train_formula_error = np.max(np.abs(formula_predictions(x_train) - y_train.to_numpy()))
        valid_formula_predictions = formula_predictions(x_valid)
        valid_formula_rmse = root_mean_squared_error(y_valid, valid_formula_predictions)
        valid_formula_error = np.max(np.abs(valid_formula_predictions - y_valid.to_numpy()))
    else:
        train_formula_error = valid_formula_error = np.inf
        valid_formula_rmse = np.inf

    if max(train_formula_error, valid_formula_error) <= FORMULA_TOLERANCE:
        artifact = {
            "kind": "formula",
            "feature_columns": model_features,
            "formula_features": list(FORMULA_FEATURES),
        }
        print(
            "Validated exact relation target = feature '6' ** 2 + feature '7'; "
            f"holdout RMSE: {valid_formula_rmse:.8f}"
        )
    else:
        model = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=1,
            max_features=1.0,
            n_jobs=-1,
            random_state=args.random_state,
        )
        model.fit(x_train, y_train)
        validation_rmse = root_mean_squared_error(y_valid, model.predict(x_valid))
        model.fit(features, target)
        artifact = {
            "kind": "extra_trees",
            "feature_columns": model_features,
            "model": model,
        }
        print(f"Extra Trees holdout RMSE: {validation_rmse:.8f}")

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.model_out)
    print(f"Saved {artifact['kind']} predictor to {args.model_out}")


if __name__ == "__main__":
    main()
