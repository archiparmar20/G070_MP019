# Drift validation: PSI tests (Ayanna)

Code under test: `src/mp019/drift.py` (`calculate_psi`, `prepare_psi_features`, `run_psi_analysis`), including the Mall-age fix merged in PR #18.
Tests: `tests/test_drift.py`. Run with `python -m pytest tests/test_drift.py`.

## Result
**37 passed.** Without the CSVs (as in CI): 34 passed, 3 skipped (the real-data tests).
`calculate_psi()` and the fixed `prepare_psi_features()` behave correctly.

## What was tested

| Area | Tests | Result |
|---|---|---|
| Identical distributions | PSI of a sample against itself is 0 | Pass |
| Similar distributions | Two samples from the same distribution give PSI < 0.1; PSI is never negative | Pass |
| Shifted distributions | Shifted sample has higher PSI than a same-distribution sample and is above 0.25; PSI grows as the shift grows (0, 0.5, 1, 2); values far outside the reference range are counted (outer bins are open) | Pass |
| NaN / inf | NaN and inf are ignored, and the result equals the PSI of the clean data; works on a pandas Series with NaN | Pass |
| Invalid input | Text values raise `ValueError` | Pass |
| Empty / invalid distributions | Empty, all-NaN or all-inf on either side raises `ValueError("... valid values ...")` (5 cases) | Pass |
| Constant data | Identical constants give 0; a constant reference with a shifted current is large; single values do not crash | Pass |
| 10 bins | Default is 10 bins; matches an independent 10-bin calculation written in the test; `bins=5` gives a different result that matches its own independent calculation | Pass |
| Six features | `prepare_psi_features` returns exactly the six numeric columns, does not modify its input, turns the sentinel 9999 into NaN, and converts Mall age from months | Pass |
| `apply_cleaning=False` | Leaves Mall age untouched; still converts the six columns to numbers | Pass |
| Six features, end to end | `run_psi_analysis` returns 6 features sorted high to low; for each of the six, shifting only that feature makes it the most drifted with PSI > 0.25 (6 cases) | Pass |
| Real data (skipped when CSVs are absent) | `charger_kw` is the most drifted (PSI about 5.332); all six values are finite and non-negative; `vehicle_age_yr` PSI is about 0.039 | Pass |

The six features: `battery_start_pct`, `session_minutes`, `charger_kw`, `temp_c`, `vehicle_age_yr`, `queue_before`.

## Findings

### 1. Mall age conversion was applied to `later.csv` too: found by these tests, fixed in PR #18
The first version of `prepare_psi_features()` divided Mall `vehicle_age_yr` by 12 for both datasets. That is right for `train.csv` (Mall age recorded in months) but wrong for `later.csv`, which is already in years: Mall ages there became about 0.33 instead of about 3.9, and the `vehicle_age_yr` PSI came out as **0.684 instead of about 0.039**.
PR #18 added `apply_cleaning=False`, and `run_psi_analysis` now uses it for `later.csv`. The most drifted feature did not change (`charger_kw`).
`test_clean_current_data_is_not_converted_again` was written as an expected failure while the bug existed; it now passes and is a normal test. Two other tests had assumed the old behaviour (they gave the reference data in years) and were updated to give train-like data with Mall age in months.

### 2. `charger_kw` drift is real
Mean `charger_kw` goes from about 31 in train to about 54 in later, for all three station types, and the ranges barely overlap (train 3 to 60 kW, later 27 to 84 kW). This is a genuine distribution shift, not a cleaning error.

### 3. Things to be aware of (no action needed)
- `calculate_psi()` builds its bins from the reference data only, so PSI is not symmetric if the two arguments are swapped. Use (train, later) in that order, as the code does.
- Values are clipped at 1e-6 to avoid log(0), so a bin that is empty on one side adds a large but finite amount.
- Common PSI reading: below 0.1 little change, 0.1 to 0.25 moderate, above 0.25 significant.

## PSI values from the fixed code (train vs later, 10 bins)

| Feature | PSI |
|---|---:|
| charger_kw | 5.3324 |
| queue_before | 0.0508 |
| temp_c | 0.0447 |
| vehicle_age_yr | 0.0389 |
| session_minutes | 0.0388 |
| battery_start_pct | 0.0303 |
