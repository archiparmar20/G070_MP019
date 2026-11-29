
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

# Project paths
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mp019.clean import clean_train

DATA_PATH = ROOT / "data" / "raw" / "later.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
CONFIG_PATH = ROOT / "params.yaml"
REPORT_PATH = ROOT / "reports" / "group_mae_report.md"

GROUPS = ["Mall", "Highway", "Residential"]


def evaluate_groups():

    print("Loading v1 model...")
    model = joblib.load(MODEL_PATH)

    print("Loading later.csv...")
    df = pd.read_csv(DATA_PATH)

    print("Loading configuration...")
    with open(CONFIG_PATH, "r") as file:
        config = yaml.safe_load(file)

    print("Applying existing preprocessing...")
    cleaned = clean_train(df, config)

    # Use exact feature names expected by v1
    features = list(model.feature_names_in_)

    missing = [col for col in features if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Missing model columns: {missing}")

    if "energy_kwh" not in cleaned.columns:
        raise ValueError("energy_kwh target column is missing")

    # Remove rows without actual target or station type
    valid = (
        cleaned["energy_kwh"].notna()
        & cleaned["station_type"].notna()
    )

    data = cleaned.loc[valid].copy()

    X = data[features]
    y = pd.to_numeric(data["energy_kwh"], errors="coerce")

    valid_target = y.notna()
    X = X.loc[valid_target]
    y = y.loc[valid_target]
    data = data.loc[valid_target]

    print("Generating v1 predictions...")
    predictions = model.predict(X)

    data["actual"] = y
    data["predicted"] = predictions

    results = []

    for group in GROUPS:

        group_data = data[
            data["station_type"].astype(str).str.strip().str.lower()
            == group.lower()
        ]

        if len(group_data) == 0:
            raise ValueError(f"No records found for {group}")

        mae = mean_absolute_error(
            group_data["actual"],
            group_data["predicted"]
        )

        results.append({
            "station_type": group,
            "records": len(group_data),
            "mae": mae
        })

        print(f"{group} MAE: {mae:.4f}")

    # Identify worst-served group
    worst = max(results, key=lambda x: x["mae"])

    # Generate Markdown report
    report = [
        "# Stage 4: Group-wise Model Performance Analysis",
        "",
        "## Objective",
        "Evaluate the existing v1 model separately for each station type.",
        "",
        "## Dataset",
        f"- Dataset: `data/raw/later.csv`",
        f"- Total evaluated records: {len(data)}",
        f"- Model: `models/model.joblib` (existing v1)",
        "",
        "## Group-wise MAE Results",
        "",
        "| Station Type | Records | MAE |",
        "|---|---:|---:|"
    ]

    for result in results:
        report.append(
            f"| {result['station_type']} | "
            f"{result['records']} | {result['mae']:.4f} |"
        )

    report.extend([
        "",
        "## Comparison and Interpretation",
        "",
        f"**Worst-served group: {worst['station_type']}**",
        "",
        f"This group has the highest MAE of {worst['mae']:.4f}.",
        "A higher MAE indicates larger average absolute prediction errors.",
        "",
        "## Conclusion",
        "",
        f"The v1 model has the highest prediction error for "
        f"the {worst['station_type']} station group. "
        "This group may require further investigation and model improvement."
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nGroup-wise evaluation completed!")
    print("Worst-served group:", worst["station_type"])
    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    evaluate_groups()
