# PSI Drift Analysis Report

## Objective
To monitor data distribution changes between the original training dataset and newer EV charging session data using Population Stability Index (PSI).

## Methodology
- Reference dataset: `data/raw/train.csv`
- Current dataset: `data/raw/later.csv`
- Six numerical features were analyzed.
- PSI was calculated using 10 bins.
- Relevant preprocessing was applied to align the datasets with the project's cleaning logic.

## PSI Results

| Feature | PSI |
|---|---:|
| charger_kw | 5.332376 |
| vehicle_age_yr | 0.684432 |
| queue_before | 0.050759 |
| temp_c | 0.044724 |
| session_minutes | 0.038762 |
| battery_start_pct | 0.030288 |

## Most Drifted Feature
`charger_kw` was identified as the most drifted feature with a PSI of 5.332376.

## Interpretation
The charger_kw distribution has undergone a substantial shift between the reference and current datasets. vehicle_age_yr also shows considerable distributional change.

The remaining four features show relatively low distributional drift based on commonly used PSI thresholds.

This indicates that the incoming EV charging data differs substantially in charger power characteristics and vehicle age characteristics compared to the original training data.

## Conclusion
The most significant drift was observed in `charger_kw`. This feature should be investigated further, and model performance should be evaluated on newer data before deciding whether retraining is necessary.

PSI measures distributional change and does not independently establish a decline in model prediction performance.