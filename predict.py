#!/usr/bin/env python3
"""Generate ordered predictions for an unlabeled CSV using a saved model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse inference input, model, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("hidden_test.csv"),
                        help="Path to the unlabeled feature CSV (default: hidden_test.csv)")
    parser.add_argument("--model", type=Path, default=Path("model.joblib"),
                        help="Path to a model artifact created by train.py")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"),
                        help="Path for the prediction CSV (default: predictions.csv)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = joblib.load(args.model)
    if not isinstance(artifact, dict) or "kind" not in artifact or "feature_columns" not in artifact:
        raise ValueError(f"Unsupported model artifact: {args.model}")

    features = pd.read_csv(args.input)
    if features.columns.duplicated().any():
        raise ValueError("Input CSV contains duplicate column names.")
    feature_columns = artifact["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in features.columns]
    if missing_columns:
        raise ValueError(f"Input CSV is missing required feature columns: {missing_columns}")
    features = features.loc[:, feature_columns]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All input feature columns must be numeric.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Input features must not contain missing or infinite values.")

    if artifact["kind"] == "formula":
        formula_features = artifact["formula_features"]
        if len(formula_features) != 2 or not set(formula_features).issubset(features.columns):
            raise ValueError("The formula model artifact has an invalid feature specification.")
        predictions = (
            np.square(features[formula_features[0]].to_numpy(dtype=float))
            + features[formula_features[1]].to_numpy(dtype=float)
        )
    elif artifact["kind"] == "extra_trees":
        predictions = artifact["model"].predict(features)
    else:
        raise ValueError(f"Unsupported model type: {artifact['kind']!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prediction": predictions}).to_csv(args.output, index=False)
    print(f"Wrote {len(predictions):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
