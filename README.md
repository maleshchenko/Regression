# Tabular regression

This project predicts the numeric `target` in `train.csv` from 53 numeric
features. The supplied `hidden_test.csv` has the same feature columns but no
target.

## Setup

Use Python 3.10 or later. From this directory, create and activate a virtual
environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Keep `train.csv` and `hidden_test.csv` in this directory, or pass their paths
with the command-line options below.

## Train

```bash
python train.py
```

This validates a deterministic feature relation on a held-out split and saves
the selected predictor as `model.joblib`. For this dataset the validated
relation is `target = feature_6 ** 2 + feature_7`; if it does not hold within
floating-point tolerance, the script trains an Extra Trees regressor instead.
Both paths print their holdout RMSE.

Optional arguments:

```text
--train PATH              Labeled CSV (default: train.csv)
--model-out PATH          Model artifact path (default: model.joblib)
--validation-size FLOAT   Holdout fraction (default: 0.2)
--random-state INTEGER    Reproducible split/model seed (default: 42)
```

## Predict

After training, run:

```bash
python predict.py
```

This reads `hidden_test.csv` and writes `predictions.csv`. The output contains
one `prediction` column, with rows in the same order as the input; the source
files provide no row identifier. Override paths with `--input PATH`,
`--model PATH`, and `--output PATH`.

## Exploratory analysis

Open `eda.ipynb` in Jupyter to review data quality, feature and target
distributions, correlations, and the discovered relation. From the project
directory, start Jupyter with:

```bash
jupyter notebook eda.ipynb
```

## Files

- `train.py` — data validation, holdout evaluation, and model artifact creation.
- `predict.py` — schema-checked batch inference from the saved artifact.
- `eda.ipynb` — exploratory data analysis and relationship checks.
- `predictions.csv` — generated predictions for the provided hidden test set.
