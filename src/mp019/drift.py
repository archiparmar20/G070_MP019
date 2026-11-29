import numpy as np
import pandas as pd

try:
    from .clean_categories import clean_categories
except ImportError:
    from mp019.clean_categories import clean_categories


def calculate_psi(reference, current, bins=10, epsilon=1e-6):
    """
    Calculate Population Stability Index (PSI)
    between a reference and current distribution.
    """

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both distributions must contain valid values.")

    # Determine bin boundaries from reference data
    ref_min = np.min(reference)
    ref_max = np.max(reference)

    # Handle constant reference features
    if ref_min == ref_max:
        ref_min -= 0.5
        ref_max += 0.5

    bin_edges = np.linspace(ref_min, ref_max, bins + 1)

    # Include values outside the reference range in the outer bins
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Count values in the same bins
    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    # Convert counts into proportions
    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    # Avoid zero proportions
    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)

    # Calculate PSI contribution for each bin
    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)

    return float(np.sum(psi_values))
def prepare_psi_features(df, config, apply_cleaning=True):
    """
    Prepare the six numerical features for PSI analysis.

    apply_cleaning=True  -> raw, messy data (train.csv): apply the project's
                            cleaning (Mall months->years, 9999 sentinel).
    apply_cleaning=False -> data that is already clean (later.csv): only
                            convert the columns to numbers. Re-applying the
                            cleaning would wrongly divide Mall ages by 12.
    """

    out = df.copy(deep=True)

    features = [
        "battery_start_pct",
        "session_minutes",
        "charger_kw",
        "temp_c",
        "vehicle_age_yr",
        "queue_before",
    ]

    if not apply_cleaning:
        for feature in features:
            out[feature] = pd.to_numeric(out[feature], errors="coerce")
        return out[features]

    # Clean categories
    out = clean_categories(out)

    # Convert Mall vehicle age from months to years
    age_config = config["cleaning"]["vehicle_age"]

    affected_station = age_config["station_type"]
    conversion_factor = age_config["conversion_factor"]

    mall_mask = (
        out["station_type"].astype("string").str.strip().str.lower()
        == affected_station.lower()
    )

    out.loc[mall_mask, "vehicle_age_yr"] = (
        pd.to_numeric(
            out.loc[mall_mask, "vehicle_age_yr"],
            errors="coerce"
        ) / conversion_factor
    )

    # Replace sentinel value in session_minutes
    sentinel_value = config["cleaning"]["session_minutes"]["sentinel_value"]

    out["session_minutes"] = out["session_minutes"].replace(
        sentinel_value, np.nan
    )

    # Convert six numerical PSI features to numeric
    features = [
        "battery_start_pct",
        "session_minutes",
        "charger_kw",
        "temp_c",
        "vehicle_age_yr",
        "queue_before",
    ]

    for feature in features:
        out[feature] = pd.to_numeric(out[feature], errors="coerce")

    return out[features]
def run_psi_analysis(reference_path, current_path, config, bins=10):
    """
    Run PSI analysis between cleaned training data
    and newer data for the six numerical features.
    """

    # Load datasets
    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    # Prepare the numerical features
    reference_features = prepare_psi_features(reference_df, config)
    # later.csv is already clean, so it must NOT be cleaned again
    current_features = prepare_psi_features(
        current_df, config, apply_cleaning=False
    )

    # Calculate PSI for each feature
    psi_results = {}

    for feature in reference_features.columns:
        psi_results[feature] = calculate_psi(
            reference_features[feature],
            current_features[feature],
            bins=bins
        )

    # Create a sorted results table
    results = pd.DataFrame(
        list(psi_results.items()),
        columns=["feature", "psi"]
    ).sort_values(by="psi", ascending=False)

    # Identify the most drifted feature
    most_drifted_feature = results.iloc[0]["feature"]

    return results, most_drifted_feature
if __name__ == "__main__":
    import yaml
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]

    config_path = project_root / "params.yaml"
    train_path = project_root / "data" / "raw" / "train.csv"
    later_path = project_root / "data" / "raw" / "later.csv"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    results, most_drifted = run_psi_analysis(
        train_path,
        later_path,
        config,
        bins=10
    )

    print("\n--- PSI Drift Report ---")
    print(results.to_string(index=False))

    print(f"\nMost drifted feature: {most_drifted}")