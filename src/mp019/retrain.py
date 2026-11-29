"""Stage 4: chronological v1/v2 retraining and champion promotion.

Run from the repository root:
    python -m src.mp019.retrain

The command expects DVC-restored data/raw/train.csv and data/raw/later.csv,
models/model.joblib, params.yaml, and the project's mlflow.db to be present.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

try:
    from .clean import MODEL_INPUT_COLUMNS, clean_train
    from .train import (
        EXPERIMENT_NAME,
        MLFLOW_DB,
        MODEL_PATH,
        REGISTERED_MODEL_NAME,
        TARGET,
    )
    from .validate_data import NUMERIC_FEATURES, validate_training_data
except ImportError:  # pragma: no cover - supports PYTHONPATH=src invocation
    from mp019.clean import MODEL_INPUT_COLUMNS, clean_train
    from mp019.train import (
        EXPERIMENT_NAME,
        MLFLOW_DB,
        MODEL_PATH,
        REGISTERED_MODEL_NAME,
        TARGET,
    )
    from mp019.validate_data import NUMERIC_FEATURES, validate_training_data

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_DATA_PATH = ROOT / "data" / "raw" / "train.csv"
LATER_DATA_PATH = ROOT / "data" / "raw" / "later.csv"
PARAMS_PATH = ROOT / "params.yaml"
REPORT_PATH = ROOT / "reports" / "retraining_report_harshit.md"
DATE_COLUMN = "date"
LATER_TRAIN_FRACTION = 0.70
PROMOTION_FACTOR = 0.92
RANDOM_STATE = 42  # logged for provenance; no random split is used in Stage 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate and select only the eight approved, non-leaking inputs."""
    validate_training_data(frame)
    expected = [
        "battery_start_pct",
        "session_minutes",
        "charger_kw",
        "temp_c",
        "vehicle_age_yr",
        "queue_before",
        "vehicle",
        "station_type",
    ]
    if list(MODEL_INPUT_COLUMNS) != expected:
        raise ValueError(
            "MODEL_INPUT_COLUMNS differs from the approved eight-feature order: "
            f"{MODEL_INPUT_COLUMNS}"
        )

    X = frame[expected].copy()
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="raise")
    if "kwh_billed_in_app" in X.columns:
        raise ValueError("Leakage column kwh_billed_in_app must not be used.")
    y = pd.to_numeric(frame[TARGET], errors="raise")
    return X, y


def chronological_later_split(
    later: pd.DataFrame, date_column: str = DATE_COLUMN
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Return the first 70% and final 30% of later.csv in stable date order."""
    if date_column not in later.columns:
        raise ValueError(
            f"Expected chronological column '{date_column}' in later.csv; "
            f"available columns: {list(later.columns)}"
        )
    ordered = later.copy()
    parsed_dates = pd.to_datetime(ordered[date_column], errors="coerce")
    if parsed_dates.isna().any():
        bad = int(parsed_dates.isna().sum())
        raise ValueError(f"{date_column} contains {bad} missing/invalid dates.")
    ordered["__stage4_sort_date"] = parsed_dates
    ordered = ordered.sort_values("__stage4_sort_date", kind="mergesort")
    ordered = ordered.drop(columns="__stage4_sort_date").reset_index(drop=True)

    split_index = int(len(ordered) * LATER_TRAIN_FRACTION)
    if split_index < 1 or split_index >= len(ordered):
        raise ValueError("later.csv must contain at least two rows for a 70/30 split.")
    later_train = ordered.iloc[:split_index].copy()
    evaluation = ordered.iloc[split_index:].copy()
    train_dates = pd.to_datetime(later_train[date_column])
    eval_dates = pd.to_datetime(evaluation[date_column])
    return later_train, evaluation, train_dates.min(), eval_dates.min()


def configure_mlflow() -> None:
    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def write_report(details: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    promoted = details["promoted"]
    decision = "PROMOTED: v2 is the champion." if promoted else (
        "NOT PROMOTED: v1 remains the champion."
    )
    content = f"""# Stage 4 â€” Model Retraining and Version Comparison (v2)

**Run completed (UTC):** {details['completed_at']}  
**Registered model:** `{REGISTERED_MODEL_NAME}`  
**Experiment:** `{EXPERIMENT_NAME}`

## Data and chronological split

- Original source: `data/raw/train.csv` â€” {details['original_rows']} rows; SHA-256 `{details['original_sha256']}`.
- New source: `data/raw/later.csv` â€” {details['later_rows']} rows; SHA-256 `{details['later_sha256']}`.
- `later.csv` was stably sorted ascending by `{DATE_COLUMN}` before splitting.
- First 70% used for v2 training: **{details['later_train_rows']} rows**, dates {details['later_train_start']} through {details['later_train_end']}.
- Last 30% held out for evaluation: **{details['evaluation_rows']} rows**, dates {details['evaluation_start']} through {details['evaluation_end']}.
- v2 training rows: cleaned original data ({details['original_clean_rows']}) plus cleaned first-70% later data ({details['later_train_rows']}) = **{details['v2_training_rows']} rows**.
- The same held-out last-30% rows were used to score v1 and v2.

## Cleaning and training procedure

Both source datasets were cleaned using the repository's `clean_train` implementation and `params.yaml`. The existing approved eight model inputs were retained: `battery_start_pct`, `session_minutes`, `charger_kw`, `temp_c`, `vehicle_age_yr`, `queue_before`, `vehicle`, and `station_type`. The post-session leakage field `kwh_billed_in_app` was excluded.

v1 used the current local champion pipeline (`models/model.joblib`). v2 was created by cloning that exact fitted pipeline's estimator and preprocessing configuration, then fitting the clone on the combined cleaned training data. No random train/test split was introduced; the later-data split is chronological.

## Evaluation on the identical holdout

| Model | MAE (kWh) |
|---|---:|
| v1 (registered version {details['v1_version']}) | {details['v1_mae']:.6f} |
| v2 (registered version {details['v2_version']}) | {details['v2_mae']:.6f} |

Relative MAE improvement: **{details['improvement_pct']:.2f}%**.  
Promotion rule: `MAE_v2 <= 0.92 * MAE_v1` (at least 8% lower MAE).  
Required maximum v2 MAE: **{details['promotion_threshold']:.6f} kWh**.  

## Promotion decision

**{decision}**

{details['decision_explanation']}

- MLflow v2 run ID: `{details['run_id']}`.
- MLflow v2 registered version: `{details['v2_version']}`.
- Champion after run: registered version `{details['champion_version']}`.
- `models/model.joblib`: {details['model_file_action']}.

## Reproducibility notes

- Data hashes, row counts, split boundaries, v1/v2 MAE, promotion threshold, and decision were logged to the `{EXPERIMENT_NAME}` MLflow experiment.
- The v1 local artifact was checked against the MLflow `champion` alias before evaluation.
- Report generated by `src/mp019/retrain.py`.
"""
    REPORT_PATH.write_text(content, encoding="utf-8")


def run(args: argparse.Namespace) -> dict:
    required = [ORIGINAL_DATA_PATH, LATER_DATA_PATH, PARAMS_PATH, MODEL_PATH, MLFLOW_DB]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required project files are missing. Restore DVC data and model files "
            "and ensure mlflow.db is present:\n  " + "\n  ".join(missing)
        )

    with PARAMS_PATH.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    raw_original = pd.read_csv(ORIGINAL_DATA_PATH)
    raw_later = pd.read_csv(LATER_DATA_PATH)
    later_train_raw, evaluation_raw, later_train_start, evaluation_start = (
        chronological_later_split(raw_later, args.date_column)
    )

    # Apply the exact project cleaning logic to all three partitions.
    original_clean = clean_train(raw_original, config)
    later_train_clean = clean_train(later_train_raw, config)
    evaluation_clean = clean_train(evaluation_raw, config)

    X_original, y_original = prepare_features(original_clean)
    X_later_train, y_later_train = prepare_features(later_train_clean)
    X_eval, y_eval = prepare_features(evaluation_clean)
    X_v2_train = pd.concat([X_original, X_later_train], ignore_index=True)
    y_v2_train = pd.concat([y_original, y_later_train], ignore_index=True)

    # Load and verify the current champion before any registry/model mutation.
    v1_pipeline = joblib.load(MODEL_PATH)
    if not hasattr(v1_pipeline, "predict"):
        raise TypeError("models/model.joblib is not a fitted prediction pipeline.")

    configure_mlflow()
    client = mlflow.tracking.MlflowClient()
    try:
        v1_model_version = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME, "champion"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve MLflow champion alias for {REGISTERED_MODEL_NAME}. "
            "Refusing to guess the current v1 version."
        ) from exc
    v1_version = str(v1_model_version.version)
    registry_v1 = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )

    v1_predictions = np.asarray(v1_pipeline.predict(X_eval), dtype=float)
    registry_predictions = np.asarray(registry_v1.predict(X_eval), dtype=float)
    if v1_predictions.shape != registry_predictions.shape or not np.allclose(
        v1_predictions, registry_predictions, rtol=1e-6, atol=1e-6
    ):
        raise RuntimeError(
            "Local models/model.joblib does not match the MLflow champion alias. "
            "No retraining/promotion was performed; reconcile v1 first."
        )
    v1_mae = float(mean_absolute_error(y_eval, v1_predictions))

    # Clone the exact v1 pipeline so preprocessing and estimator settings remain
    # identical; only the additional training observations change.
    v2_pipeline = clone(v1_pipeline)
    v2_pipeline.fit(X_v2_train, y_v2_train)
    v2_predictions = np.asarray(v2_pipeline.predict(X_eval), dtype=float)
    v2_mae = float(mean_absolute_error(y_eval, v2_predictions))
    threshold = PROMOTION_FACTOR * v1_mae
    promoted = v2_mae <= threshold
    improvement_pct = ((v1_mae - v2_mae) / v1_mae * 100.0) if v1_mae else 0.0

    original_hash = sha256(ORIGINAL_DATA_PATH)
    later_hash = sha256(LATER_DATA_PATH)
    eval_dates = pd.to_datetime(evaluation_raw[args.date_column])
    later_train_dates = pd.to_datetime(later_train_raw[args.date_column])

    with mlflow.start_run(run_name="stage4-retraining-v2") as run_context:
        mlflow.log_params(
            {
                "stage": "4",
                "model_version_candidate": "v2",
                "base_champion_version": v1_version,
                "later_train_fraction": LATER_TRAIN_FRACTION,
                "promotion_factor": PROMOTION_FACTOR,
                "date_column": args.date_column,
                "original_rows": len(original_clean),
                "later_rows": len(raw_later),
                "later_train_rows": len(later_train_clean),
                "evaluation_rows": len(evaluation_clean),
                "v2_training_rows": len(X_v2_train),
                "original_sha256": original_hash,
                "later_sha256": later_hash,
                "pipeline_source": "clone_of_registered_champion_local_pipeline",
            }
        )
        mlflow.log_metrics(
            {
                "mae_v1_same_holdout": v1_mae,
                "mae_v2_same_holdout": v2_mae,
                "v2_promotion_threshold": threshold,
                "mae_improvement_pct": improvement_pct,
                "v2_promoted": float(promoted),
            }
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=v2_pipeline,
            name="model",
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )
        run_id = run_context.info.run_id

    # Register v2 whether or not it wins; only a passing candidate changes alias.
    v2_registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=REGISTERED_MODEL_NAME,
        await_registration_for=300,
    )
    v2_version = str(v2_registered.version)
    client.set_model_version_tag(v2_registered.name, v2_version, "stage", "4")
    client.set_model_version_tag(
        v2_registered.name, v2_version, "promotion_passed", str(promoted).lower()
    )

    champion_version = v1_version
    model_file_action = "left unchanged; v1 remains the local champion"
    decision_explanation = (
        f"v2 MAE ({v2_mae:.6f}) is at or below 92% of v1 MAE "
        f"({threshold:.6f}), so the champion alias was moved from v{v1_version} "
        f"to v{v2_version}."
        if promoted
        else f"v2 MAE ({v2_mae:.6f}) is greater than the required maximum "
        f"({threshold:.6f}); the champion alias remains on v{v1_version}."
    )

    if promoted:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix="model-champion-", suffix=".joblib", dir=MODEL_PATH.parent
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            joblib.dump(v2_pipeline, temporary_path)
            # Alias first; if replacing the local file fails, roll alias back.
            client.set_registered_model_alias(
                REGISTERED_MODEL_NAME, "champion", v2_version
            )
            try:
                os.replace(temporary_path, MODEL_PATH)
            except Exception:
                client.set_registered_model_alias(
                    REGISTERED_MODEL_NAME, "champion", v1_version
                )
                raise
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        champion_version = v2_version
        model_file_action = "replaced with the promoted v2 fitted pipeline"

    details = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "original_rows": len(raw_original),
        "original_clean_rows": len(original_clean),
        "later_rows": len(raw_later),
        "later_train_rows": len(later_train_clean),
        "evaluation_rows": len(evaluation_clean),
        "v2_training_rows": len(X_v2_train),
        "later_train_start": str(later_train_dates.min().date()),
        "later_train_end": str(later_train_dates.max().date()),
        "evaluation_start": str(eval_dates.min().date()),
        "evaluation_end": str(eval_dates.max().date()),
        "original_sha256": original_hash,
        "later_sha256": later_hash,
        "v1_version": v1_version,
        "v2_version": v2_version,
        "champion_version": champion_version,
        "v1_mae": v1_mae,
        "v2_mae": v2_mae,
        "promotion_threshold": threshold,
        "improvement_pct": improvement_pct,
        "promoted": promoted,
        "decision_explanation": decision_explanation,
        "model_file_action": model_file_action,
        "run_id": run_id,
    }
    write_report(details)

    print("\n========== STAGE 4 RESULT ==========\n")
    print(f"v1 version: {v1_version} | MAE: {v1_mae:.6f}")
    print(f"v2 version: {v2_version} | MAE: {v2_mae:.6f}")
    print(f"Required v2 MAE: <= {threshold:.6f}")
    print(f"Improvement: {improvement_pct:.2f}%")
    print(f"Decision: {'PROMOTE v2' if promoted else 'KEEP v1'}")
    print(f"Champion version: {champion_version}")
    print(f"Report: {REPORT_PATH}")
    return details


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrain MP019 v2 and compare it with v1 on a chronological holdout."
    )
    parser.add_argument(
        "--date-column",
        default=DATE_COLUMN,
        help="Chronological column in later.csv (default: date).",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
