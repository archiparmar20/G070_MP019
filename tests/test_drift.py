"""Tests for the PSI drift code in src/mp019/drift.py.

All tests build their own small data, so they run in CI without the CSVs.
Two tests at the end use the real data and are skipped when it is missing.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.mp019.drift import calculate_psi, prepare_psi_features, run_psi_analysis

FEATURES = [
    "battery_start_pct",
    "session_minutes",
    "charger_kw",
    "temp_c",
    "vehicle_age_yr",
    "queue_before",
]
CONFIG = {
    "cleaning": {
        "vehicle_age": {"station_type": "Mall", "conversion_factor": 12},
        "session_minutes": {"sentinel_value": 9999},
    }
}


def _normal(n=2000, mean=0.0, std=1.0, seed=0):
    return np.random.default_rng(seed).normal(mean, std, n)


def _manual_psi(ref, cur, bins=10, eps=1e-6):
    """Independent PSI: equal-width bins on the reference, open outer bins."""
    edges = np.linspace(ref.min(), ref.max(), bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _frame(n=300, seed=0, shift=None):
    """Small synthetic frame with the six numeric features and station_type."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "battery_start_pct": rng.uniform(5, 95, n),
        "session_minutes": rng.uniform(20, 240, n),
        "charger_kw": rng.uniform(3, 60, n),
        "temp_c": rng.normal(25, 6, n),
        "vehicle_age_yr": rng.uniform(0, 8, n),
        "queue_before": rng.integers(0, 12, n).astype(float),
        "station_type": rng.choice(["Mall", "Highway", "Residential"], n),
    })
    if shift:
        for col, add in shift.items():
            df[col] = df[col] + add
    return df


def _train_like(seed=0, n=300):
    """Like the real train.csv: Mall vehicle age is recorded in months."""
    df = _frame(n=n, seed=seed)
    df.loc[df.station_type == "Mall", "vehicle_age_yr"] *= 12
    return df


# ---------- identical and similar distributions ----------

def test_identical_distributions_give_zero():
    x = _normal()
    assert calculate_psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_same_distribution_different_samples_is_small():
    psi = calculate_psi(_normal(seed=1), _normal(seed=2))
    assert 0 <= psi < 0.1  # below the usual "no real change" threshold


def test_psi_is_never_negative():
    for seed in range(5):
        assert calculate_psi(_normal(seed=seed), _normal(mean=0.3, seed=seed + 10)) >= 0


# ---------- shifted distributions ----------

def test_shifted_distribution_has_higher_psi():
    ref = _normal(seed=1)
    same = calculate_psi(ref, _normal(seed=2))
    shifted = calculate_psi(ref, _normal(mean=1.0, seed=3))
    assert shifted > same
    assert shifted > 0.25  # "significant change" threshold


def test_psi_grows_as_the_shift_grows():
    ref = _normal(seed=1)
    values = [calculate_psi(ref, _normal(mean=m, seed=5)) for m in (0.0, 0.5, 1.0, 2.0)]
    assert values == sorted(values)
    assert values[-1] > values[0]


def test_values_outside_reference_range_are_counted():
    ref = np.linspace(0, 10, 500)
    far = np.linspace(100, 110, 500)  # entirely outside the reference range
    assert calculate_psi(ref, far) > 1.0


# ---------- NaN and invalid values ----------

def test_nan_and_inf_are_ignored():
    ref, cur = _normal(seed=1), _normal(mean=0.5, seed=2)
    clean = calculate_psi(ref, cur)
    dirty_ref = np.concatenate([ref, [np.nan, np.inf, -np.inf]])
    dirty_cur = np.concatenate([cur, [np.nan, np.nan]])
    assert calculate_psi(dirty_ref, dirty_cur) == pytest.approx(clean)


def test_pandas_series_with_nan_works():
    ref = pd.Series(_normal(seed=1))
    cur = pd.Series(_normal(mean=0.5, seed=2))
    ref.iloc[::10] = np.nan
    assert np.isfinite(calculate_psi(ref, cur))


def test_text_values_raise_value_error():
    with pytest.raises(ValueError):
        calculate_psi(["a", "b", "c"], [1.0, 2.0, 3.0])


# ---------- empty or invalid distributions ----------

@pytest.mark.parametrize("ref, cur", [
    ([], [1.0, 2.0]),
    ([1.0, 2.0], []),
    ([], []),
    ([np.nan, np.nan], [1.0, 2.0]),
    ([1.0, 2.0], [np.nan, np.inf]),
])
def test_empty_or_all_invalid_raises_value_error(ref, cur):
    with pytest.raises(ValueError, match="valid values"):
        calculate_psi(ref, cur)


def test_constant_reference_identical_is_zero():
    assert calculate_psi([5.0] * 50, [5.0] * 50) == pytest.approx(0.0, abs=1e-9)


def test_constant_reference_with_shifted_current_is_large():
    assert calculate_psi([5.0] * 50, [9.0] * 50) > 1.0


def test_single_value_each_does_not_crash():
    assert np.isfinite(calculate_psi([1.0], [1.0]))


# ---------- 10 bins ----------

def test_default_is_ten_bins():
    ref, cur = _normal(seed=1), _normal(mean=0.7, seed=2)
    assert calculate_psi(ref, cur) == calculate_psi(ref, cur, bins=10)


def test_matches_independent_ten_bin_calculation():
    ref, cur = _normal(seed=1), _normal(mean=0.7, std=1.3, seed=2)
    assert calculate_psi(ref, cur, bins=10) == pytest.approx(_manual_psi(ref, cur, 10))


def test_number_of_bins_changes_the_result():
    ref, cur = _normal(seed=1), _normal(mean=0.7, seed=2)
    assert calculate_psi(ref, cur, bins=10) != calculate_psi(ref, cur, bins=5)
    assert calculate_psi(ref, cur, bins=5) == pytest.approx(_manual_psi(ref, cur, 5))


# ---------- the six numerical features ----------

def test_prepare_returns_exactly_the_six_numeric_features():
    out = prepare_psi_features(_frame(), CONFIG)
    assert list(out.columns) == FEATURES
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in FEATURES)


def test_prepare_does_not_change_the_input():
    df = _frame()
    before = df.copy()
    prepare_psi_features(df, CONFIG)
    pd.testing.assert_frame_equal(df, before)


def test_prepare_turns_sentinel_into_nan():
    df = _frame()
    df.loc[:4, "session_minutes"] = 9999
    out = prepare_psi_features(df, CONFIG)
    assert out["session_minutes"].isna().sum() == 5


def test_prepare_converts_mall_age_from_months():
    df = _frame(n=6)
    df["station_type"] = ["Mall", "Mall", "Highway", "Highway", "Residential", "Mall "]
    df["vehicle_age_yr"] = [24.0, 36.0, 3.0, 4.0, 5.0, 48.0]
    out = prepare_psi_features(df, CONFIG)["vehicle_age_yr"].tolist()
    assert out == [2.0, 3.0, 3.0, 4.0, 5.0, 4.0]


def test_run_analysis_returns_six_sorted_features(tmp_path):
    _train_like(seed=1).to_csv(tmp_path / "ref.csv", index=False)  # raw train (months)
    _frame(seed=2).to_csv(tmp_path / "cur.csv", index=False)       # clean later (years)
    results, most = run_psi_analysis(tmp_path / "ref.csv", tmp_path / "cur.csv", CONFIG)
    assert sorted(results["feature"]) == sorted(FEATURES)
    assert results["psi"].is_monotonic_decreasing
    assert most == results.iloc[0]["feature"]
    assert (results["psi"] < 0.25).all()  # same distribution, no big drift


@pytest.mark.parametrize("feature, shift", [
    ("battery_start_pct", 60),
    ("session_minutes", 300),
    ("charger_kw", 40),
    ("temp_c", 25),
    ("vehicle_age_yr", 20),
    ("queue_before", 20),
])
def test_each_feature_is_detected_when_it_drifts(tmp_path, feature, shift):
    # use Highway rows so the Mall month-conversion cannot interfere
    ref = _frame(seed=1).assign(station_type="Highway")
    cur = _frame(seed=2, shift={feature: shift}).assign(station_type="Highway")
    ref.to_csv(tmp_path / "ref.csv", index=False)
    cur.to_csv(tmp_path / "cur.csv", index=False)
    results, most = run_psi_analysis(tmp_path / "ref.csv", tmp_path / "cur.csv", CONFIG)
    assert most == feature
    assert results.set_index("feature").loc[feature, "psi"] > 0.25


# ---------- Mall age: cleaning must apply to train only (fixed in PR #18) ----------

def test_clean_current_data_is_not_converted_again(tmp_path):
    ref = _train_like(seed=1)  # months for Mall
    cur = _frame(seed=2)       # already in years, same distribution
    ref.to_csv(tmp_path / "ref.csv", index=False)
    cur.to_csv(tmp_path / "cur.csv", index=False)
    results, _ = run_psi_analysis(tmp_path / "ref.csv", tmp_path / "cur.csv", CONFIG)
    assert results.set_index("feature").loc["vehicle_age_yr", "psi"] < 0.1


def test_apply_cleaning_false_leaves_mall_age_alone():
    df = _frame(n=4)
    df["station_type"] = "Mall"
    df["vehicle_age_yr"] = [24.0, 36.0, 48.0, 60.0]
    out = prepare_psi_features(df, CONFIG, apply_cleaning=False)
    assert out["vehicle_age_yr"].tolist() == [24.0, 36.0, 48.0, 60.0]


def test_apply_cleaning_false_still_converts_to_numbers():
    df = _frame(n=3)
    df["charger_kw"] = ["30.5", "x", "40"]
    out = prepare_psi_features(df, CONFIG, apply_cleaning=False)
    assert list(out.columns) == FEATURES
    assert out["charger_kw"].iloc[0] == 30.5 and np.isnan(out["charger_kw"].iloc[1])


# ---------- real data (skipped when the CSVs are not present) ----------

ROOT = Path(__file__).resolve().parents[1]
TRAIN, LATER = ROOT / "data" / "raw" / "train.csv", ROOT / "data" / "raw" / "later.csv"
needs_data = pytest.mark.skipif(not (TRAIN.exists() and LATER.exists()),
                                reason="CSV files are not in the repo")


@needs_data
def test_real_data_charger_kw_is_most_drifted():
    results, most = run_psi_analysis(TRAIN, LATER, CONFIG)
    assert most == "charger_kw"
    assert results.set_index("feature").loc["charger_kw", "psi"] == pytest.approx(5.3324, abs=1e-3)


@needs_data
def test_real_data_has_all_six_finite_values():
    results, _ = run_psi_analysis(TRAIN, LATER, CONFIG)
    assert len(results) == 6
    assert np.isfinite(results["psi"]).all() and (results["psi"] >= 0).all()


@needs_data
def test_real_data_vehicle_age_shows_low_drift():
    results, _ = run_psi_analysis(TRAIN, LATER, CONFIG)
    assert results.set_index("feature").loc["vehicle_age_yr", "psi"] == pytest.approx(0.0389, abs=1e-3)
