# PSI Drift Analysis Report

## Objective
To monitor data distribution changes between the original training dataset and newer EV charging session data using Population Stability Index (PSI).

## Methodology
- Reference dataset: `data/raw/train.csv`
- Current dataset: `data/raw/later.csv`
- Six numerical features were analyzed.
- PSI was calculated using 10 bins.
- The project's cleaning logic (Mall vehicle age months to years, 9999 sentinel) was applied to `train.csv` only. `later.csv` is already clean, so it was only converted to numeric.

## PSI Results

| Feature | PSI |
|---|---:|
| charger_kw | 5.332376 |
| queue_before | 0.050759 |
| temp_c | 0.044724 |
| vehicle_age_yr | 0.038909 |
| session_minutes | 0.038762 |
| battery_start_pct | 0.030288 |

## Most Drifted Feature
`charger_kw` was identified as the most drifted feature with a PSI of 5.332376.

## Interpretation
The `charger_kw` distribution has shifted substantially: train chargers range 3-60 kW, while later chargers range 27-84 kW.

The remaining five features, including `vehicle_age_yr`, show low drift (PSI below 0.1) under commonly used PSI thresholds.

## Conclusion
The most significant drift was observed in `charger_kw`. This feature should be investigated further, and model performance should be evaluated on newer data before deciding whether retraining is necessary.

PSI measures distributional change and does not independently establish a decline in model prediction performance.