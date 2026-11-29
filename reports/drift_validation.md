# Drift validation: PSI tests (Ayanna)

Code under test: `src/mp019/drift.py` (`calculate_psi`, `prepare_psi_features`, `run_psi_analysis`).
Tests: `tests/test_drift.py`. Run with `python -m pytest tests/test_drift.py -rx`.

## Result
**33 passed, 1 expected failure (xfail).** Without the CSVs (as in CI): 31 passed, 2 skipped, 1 xfail.
`calculate_psi()` behaves correctly. One problem was found in `prepare_psi_features()` (see Finding 1).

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
| Six features, end to end | `run_psi_analysis` returns 6 features sorted high to low; for each of the six, shifting only that feature makes it the most drifted with PSI > 0.25 (6 cases) | Pass |
| Real data (skipped when CSVs are absent) | `charger_kw` is the most drifted (PSI about 5.332); all six values are finite and non-negative | Pass |

The six features: `battery_start_pct`, `session_minutes`, `charger_kw`, `temp_c`, `vehicle_age_yr`, `queue_before`.

## Findings

### 1. Mall age conversion is applied to `later.csv` too (bug, not fixed in this PR)
`prepare_psi_features()` divides `vehicle_age_yr` by 12 for Mall rows, which is right for `train.csv` (Mall age was recorded in months). The same function is used for `later.csv`, which is already clean and in years. Mall ages in `later.csv` therefore become about 0.33 instead of about 3.9.

| | Mall mean age before | after /12 |
|---|---|---|
| train.csv | 47.82 (months) | 3.98 (years, correct) |
| later.csv | 3.91 (years) | 0.33 (wrong) |

Effect on `vehicle_age_yr` PSI: **0.684 as implemented vs about 0.039 with `later.csv` left as it is.** So the current `reports/drift_report.md` overstates drift for this feature, and its "considerable change in vehicle age" conclusion does not hold. The most drifted feature does not change (`charger_kw`, 5.33). Suggested fix: apply the Mall conversion only to the reference (train) data. This is covered by `test_clean_current_data_is_not_converted_again`, marked `xfail` until it is fixed (it will then show as XPASS).

### 2. `charger_kw` drift is real
Mean `charger_kw` goes from about 31 in train to about 54 in later, for all three station types, and the ranges barely overlap (train 3 to 60 kW, later 27 to 84 kW). This is a genuine distribution shift, not a cleaning error.

### 3. Things to be aware of (no action needed)
- `calculate_psi()` builds its bins from the reference data only, so PSI is not symmetric if the two arguments are swapped. Use (train, later) in that order, as the code does.
- Values are clipped at 1e-6 to avoid log(0), so a bin that is empty on one side adds a large but finite amount.
- Common PSI reading used above: below 0.1 little change, 0.1 to 0.25 moderate, above 0.25 significant.

## PSI values from the current code (train vs later, 10 bins)

| Feature | PSI |
|---|---:|
| charger_kw | 5.3324 |
| vehicle_age_yr | 0.6844 (affected by Finding 1) |
| queue_before | 0.0508 |
| temp_c | 0.0447 |
| session_minutes | 0.0388 |
| battery_start_pct | 0.0303 |
