# G070 — EV Charging Session Energy Prediction (MP019)

**Course:** SCSE3040 — Machine Learning Operations  
**Group:** G070 | **Batch:** 51

## Team Members

| Name | Enrolment Number |
|---|---|
| Ayanna Tyagi | S24CSEU0125 |
| Vanshika Sharma | S24CSEU0145 |
| Harshit Singh | S24CSEU0731 |
| Atharv Arora | S24CSEU2439 |
| Archi Parmar | S24CSEU1671 |

## Project Overview

This project predicts the energy consumed during an EV charging session (in kWh) using session-related features. It demonstrates an end-to-end MLOps workflow involving data cleaning, model training, experiment tracking, drift monitoring, retraining, model deployment and automated testing.

## Workflow

- **Data auditing & cleaning:** Identified and handled data leakage, unit inconsistencies, sentinel values, target errors and categorical spelling variations.
- **Model training:** Developed a regression pipeline using numerical and categorical features.
- **Experiment tracking:** Used MLflow to track experiments and register models.
- **Drift monitoring:** Used Population Stability Index (PSI) to monitor changes in incoming data.
- **Evaluation:** Evaluated performance overall and across station types.
- **Retraining:** Retrained the model using additional chronological data and compared v1 and v2.
- **Deployment:** Served predictions using FastAPI, Docker and Kubernetes.
- **Testing & CI:** Used pytest and GitHub Actions for automated testing.

## Features Used

The model uses the following eight features:

`battery_start_pct`, `session_minutes`, `charger_kw`, `temp_c`, `vehicle_age_yr`, `queue_before`, `vehicle`, `station_type`

The leakage column `kwh_billed_in_app` was excluded.

## Model Monitoring

### PSI Results

| Feature | PSI |
|---|---:|
| battery_start_pct | 0.030288 |
| session_minutes | 0.038762 |
| charger_kw | 5.332376 |
| temp_c | 0.044724 |
| vehicle_age_yr | 0.038909 |
| queue_before | 0.050759 |

The most drifted feature was `charger_kw`.

### Group-wise MAE

| Station Type | MAE (kWh) |
|---|---:|
| Mall | 5.7977 |
| Highway | 5.2520 |
| Residential | 18.6537 |

Residential stations were the worst-served group.

## Model Retraining & Promotion

The new model (v2) was trained using the cleaned original dataset combined with the first 70% of chronologically sorted `later.csv`. The remaining 30% was used to evaluate both models on the same holdout data.

| Model | MAE (kWh) |
|---|---:|
| v1 | 10.751424 |
| v2 | 5.183353 |

- **MAE improvement:** 51.79%
- **Promotion threshold:** At least 8% improvement.
- **Result:** v2 passed the promotion condition and was promoted as the champion model.

## API

The model is served through FastAPI.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/predict` | POST | Predict charging energy consumption |

### Run locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

## Deployment

- **Docker:** Containerized the FastAPI application.
- **Kubernetes:** Deployed the application with 3 replicas and a ClusterIP service.
- **CI:** GitHub Actions runs the automated test suite.

## Testing

The project uses pytest for testing API functionality, data cleaning, drift monitoring, health checks and prediction logging.

**Verified test result: 49 passed.**

## Technologies

Python, Pandas, NumPy, Scikit-learn, MLflow, FastAPI, Docker, Kubernetes, DVC, Pytest, GitHub Actions.

## Project Reports

Detailed data audits, drift analysis, group-wise evaluation, retraining results and findings are available in the `reports/` directory.
