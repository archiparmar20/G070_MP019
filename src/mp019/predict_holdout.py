"""Stage 4: predict energy_kwh for every row of the holdout file.

Loads the champion pipeline from models/model.joblib, prepares the eight
model inputs, and writes predictions/holdout_predictions.csv with exactly
two columns: record_id,prediction.

Preprocessing: holdout_features.csv is clean, like later.csv (Mall vehicle
ages are already in years and spellings are correct), so the Mall
months-to-years conversion in clean_train is NOT applied; doing so would
divide real ages by 12. Only the safe steps are applied: category
spelling fixes, the session_minutes sentinel from params.yaml becomes
missing (the pipeline imputes it), and numeric columns are coerced.

Usage (from repo root):
    python -m src.mp019.predict_holdout
"""
import argparse
import math
from pathlib import Path

import joblib
import pandas as pd
import yaml

try:
    from .clean import MODEL_INPUT_COLUMNS
    from .clean_categories import clean_categories
except ImportError:
    from mp019.clean import MODEL_INPUT_COLUMNS
    from mp019.clean_categories import clean_categories

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_PATH = ROOT / "data" / "raw" / "holdout_features.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
PARAMS_PATH = ROOT / "params.yaml"
OUTPUT_PATH = ROOT / "predictions" / "holdout_predictions.csv"

ID_COLUMN = "record_id"
OUTPUT_COLUMNS = [ID_COLUMN, "prediction"]
NUMERIC_COLUMNS = MODEL_INPUT_COLUMNS[:6]
EXPECTED_ROWS = 250


def prepare_features(holdout: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return the eight model inputs, in training order, for each row."""
    missing = [c for c in [ID_COLUMN] + MODEL_INPUT_COLUMNS if c not in holdout.columns]
    if missing:
        raise ValueError(f"Holdout file is missing columns: {missing}")

    out = clean_categories(holdout)
    sentinel = config["cleaning"]["session_minutes"]["sentinel_value"]
    out["session_minutes"] = out["session_minutes"].replace(sentinel, float("nan"))
    for column in NUMERIC_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="raise")
    return out[MODEL_INPUT_COLUMNS]


def predict(holdout: pd.DataFrame, model, config: dict) -> pd.DataFrame:
    features = prepare_features(holdout, config)
    return pd.DataFrame({
        ID_COLUMN: holdout[ID_COLUMN].to_numpy(),
        "prediction": model.predict(features).astype(float),
    })


def verify(predictions: pd.DataFrame, holdout: pd.DataFrame, expected_rows: int) -> None:
    """Fail loudly unless the file is exactly what the marking tool expects."""
    if list(predictions.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"Columns must be {OUTPUT_COLUMNS}, got {list(predictions.columns)}")
    if len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(predictions)}")
    ids = predictions[ID_COLUMN]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("record_id values must be present and unique")
    if set(ids) != set(holdout[ID_COLUMN]):
        raise ValueError("record_id values do not match the holdout file")
    values = pd.to_numeric(predictions["prediction"], errors="coerce")
    if values.isna().any() or not all(math.isfinite(v) for v in values):
        raise ValueError("Every prediction must be a finite number")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--holdout", type=Path, default=HOLDOUT_PATH)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--out", type=Path, default=OUTPUT_PATH)
    ap.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    args = ap.parse_args()

    for path in (args.holdout, args.model, PARAMS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Not found: {path}")

    holdout = pd.read_csv(args.holdout)
    config = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    model = joblib.load(args.model)

    predictions = predict(holdout, model, config)
    verify(predictions, holdout, args.expected_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out, index=False)

    # Re-read the saved file and check it again, exactly as it was written
    verify(pd.read_csv(args.out), holdout, args.expected_rows)

    print(f"Model: {args.model}")
    print(f"Holdout rows: {len(holdout)}")
    print(f"Saved: {args.out}")
    print(f"Columns: {','.join(OUTPUT_COLUMNS)}")
    print("Prediction summary (kWh):")
    print(predictions["prediction"].describe().round(3).to_string())
    print("Verification passed: all rows predicted, format correct.")


if __name__ == "__main__":
    main()
