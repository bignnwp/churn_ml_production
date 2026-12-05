# Flask A/B testing router

## Architecture

- Variant A delegates prediction to the existing FastAPI endpoint (`/predict`).
- Variant B loads `ChurnAutoMLCandidate` from MLflow Registry in the isolated
  `churn-automl` environment.
- User assignment is deterministic for a given `user_id` and current traffic
  split. The assignment is recalculated from the hash; changing the split can
  therefore move users between variants.
- Predictions and delayed labels are stored in SQLite.

## Install

Activate the isolated environment and install the Flask router dependencies:

```powershell
python -m pip install Flask==3.1.1 requests pytest
```

The environment should also contain the versions already used for the AutoML
candidate, including `mlflow==2.16.0`, `pycaret==3.3.2`, `scikit-learn==1.4.2`,
`pandas==2.1.4`, `numpy==1.26.4`, and `scipy==1.11.4`.

Run commands from the repository root so `src.churn_ml` imports resolve.

## Environment variables

```powershell
$env:PRODUCTION_API_URL = "http://localhost:8000/predict"
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow_automl_216.db"
$env:MLFLOW_MODEL_URI = "models:/ChurnAutoMLCandidate/1"
$env:AB_TESTING_DB = "data/ab_testing.sqlite"
```

## Run

Start the existing Docker services first, then start the router:

```powershell
python -m src.churn_ml.ab_testing.app
```

The router listens on `http://127.0.0.1:5000`.

## Endpoints

- `GET /health` — dependency/model readiness.
- `GET /config` — current traffic split.
- `POST /predict` — JSON with the seven raw customer features and either an
  `X-User-ID` header or `user_id` property.
- `POST /feedback` — JSON `{ "request_id": "...", "actual": 0 }`.
- `GET /report` — classification metrics and exploratory statistical tests
  for predictions with feedback.
- `POST /admin/traffic` — JSON `{ "variant_a_percent": 70 }`.
- `POST /admin/reload` — reloads the registered AutoML model.

Example:

```powershell
$body = @{
  Age = 35
  NumOfProducts = 2
  Balance = 1000
  EstimatedSalary = 50000
  IsActiveMember = 1
  Geography = "France"
  Gender = "Female"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:5000/predict" `
  -Method Post -Headers @{"X-User-ID"="customer-123"} `
  -ContentType "application/json" -Body $body
```

## Tests

```powershell
python -m pytest tests/test_ab_testing.py -q
```

## Important interpretation notes

- The A/B allocation is deterministic hashing, not a persisted assignment table.
  A traffic-split change may change assignments for some users.
- The chi-square test compares correct/incorrect classification proportions.
- Welch's t-test compares predicted churn probabilities. It is descriptive and
  does not establish a causal treatment effect.
- ROC-AUC is reported only when both target classes are present in a variant.
- Protect administrative endpoints before exposing this service outside a
  trusted local environment.
