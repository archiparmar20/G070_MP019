# Stage 4: Group-wise Model Performance Analysis

## Objective
Evaluate the existing v1 model separately for each station type.

## Dataset
- Dataset: `data/raw/later.csv`
- Total evaluated records: 300
- Model: `models/model.joblib` (existing v1)

## Group-wise MAE Results

| Station Type | Records | MAE |
|---|---:|---:|
| Mall | 100 | 5.7977 |
| Highway | 84 | 5.2520 |
| Residential | 116 | 18.6537 |

## Comparison and Interpretation

**Worst-served group: Residential**

This group has the highest MAE of 18.6537.
A higher MAE indicates larger average absolute prediction errors.

## Conclusion

The v1 model has the highest prediction error for the Residential station group. This group may require further investigation and model improvement.