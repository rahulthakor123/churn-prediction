# Customer Churn Prediction

End-to-end telecom customer churn prediction project built on the Cell2Cell dataset (`51,047` rows, `56` features, `28.8%` churn rate). Includes EDA, leakage-checked experiments, Optuna + MLflow hyperparameter tuning, SHAP explainability, profit-based threshold selection, a CLI scorer, a FastAPI inference service, a Streamlit dashboard, and Docker/Render deployment configs.

## Model & Evaluation Summary

5-fold cross-validation on the training split (from `models/experiment_results.csv`):

| Model | ROC-AUC | PR-AUC | Lift@10% |
| --- | --- | --- | --- |
| Logistic Regression (full pipeline) | 0.622 ± 0.010 | 0.388 | 1.55 |
| Random Forest (full pipeline) | 0.671 ± 0.009 | 0.442 | 1.83 |
| **XGBoost (full pipeline)** | **0.683 ± 0.010** | **0.463** | **1.90** |
| XGBoost (no class weights) | 0.683 ± 0.009 | 0.463 | 1.93 |
| XGBoost (drop Retention cols) | 0.681 ± 0.009 | 0.461 | 1.90 |

Feature engineering (`models/experiment_fe_results.csv`) lifted Logistic Regression (`0.622` → `0.654` with `usage_ratios`, `call_quality`, and `lifecycle`), while XGBoost stayed flat (`0.683`–`0.684`), so `engineered: []` is kept in `config.yaml`.

Final held-out test-set results (`reports/test_metrics.json`):

- **ROC-AUC:** `0.6809` (95% CI: `0.6699`–`0.6923`)
- **PR-AUC:** `0.4617`
- **Lift (top 10%):** `1.965x`
- **Chosen threshold:** `0.43` (contacts `13.2%` of customers, precision `53.8%`, recall `24.6%`)
- **Expected profit / 1,000 customers:** `$1,108.7` vs `-$14,066.6` when contacting everyone

> **Note:** Business assumptions in `config.yaml` (`customer_value: 300`, `offer_cost: 40`, `offer_success_rate: 0.30`) are placeholders for backtesting and threshold optimization. Replace them with real company numbers before production use.

Top 5 global SHAP drivers (`reports/shap_importance.csv`): `CurrentEquipmentDays` (0.286), `MonthlyMinutes` (0.192), `MonthsInService` (0.170), `PercChangeMinutes` (0.163), `UniqueSubs` (0.083).

## Project Structure

```text
api/main.py            FastAPI inference service (/, /health, /predict, /docs)
app/dashboard.py       Streamlit dashboard (at-risk list, SHAP lookup, model report)
src/features.py        Config loading, data cleaning, optional FE, preprocessor
src/model_io.py        Portable model serialization (prep.joblib + xgb_model.json)
src/experiments.py     CV ablations (LR, RF, XGB, cleaning, flags, Retention cols)
src/experiments_fe.py  CV comparison of engineered feature groups
src/tune.py            Optuna + MLflow hyperparameter tuning
src/finalize.py        Refits final model and exports portable artifacts
src/evaluate.py        OOF profit threshold selection and one-time test evaluation
src/explain.py         Global and local SHAP plots/table
src/predict.py         CLI scorer for single JSON records or batch CSV/ZIP files
src/make_sample.py     Exports high- and low-risk sample payloads to reports/
tests/test_app.py      Automated unit and API integration tests
models/                Saved preprocessor, XGBoost JSON model, threshold, CV tables
reports/               Test metrics, SHAP artifacts, profit curve, sample payloads
Dockerfile             Container image for both API and dashboard
docker-compose.yml     Local two-service stack (API :8000, Dashboard :8501)
render.yaml            Render Blueprint for deploying API and dashboard
```

## Quickstart (Local Python)

Use Python 3.10 to match the environment that produced `models/prep.joblib`.

```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS/Linux:        source venv/bin/activate
pip install -r requirements.txt
```

Start the FastAPI service:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Start the Streamlit dashboard (in another terminal):

```bash
streamlit run app/dashboard.py --server.port 8501
```

Score records from the CLI:

```bash
# Single customer JSON with SHAP explanations
python -m src.predict --input reports/sample_high.json

# Batch CSV/ZIP scoring
python -m src.predict --input data/cell2celltrain.csv.zip --output reports/batch_predictions.csv
```

## Quickstart (Docker Compose)

```bash
docker compose up --build
```

- **API:** `http://localhost:8000` (interactive docs at `/docs`, health check at `/health`)
- **Dashboard:** `http://localhost:8501`

## API Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @reports/sample_high.json
```

Partial records are accepted (missing features are imputed). Unknown feature names return HTTP `422`.

Endpoints:
- `GET /` — service metadata and links
- `GET /health` — liveness status and active threshold
- `POST /predict` — churn probability, risk tier, contact recommendation, and top 5 SHAP reasons

## Cloud Deployment

The `Dockerfile` binds to `$PORT` (default `8000`) and omits `data/` via `.dockerignore`. When `data/cell2celltrain.csv.zip` is absent, the dashboard automatically loads the bundled sample customers in `reports/` and provides a sidebar CSV/ZIP uploader.

### Option 1: Render (Blueprint)

1. Push this repository to GitHub (commit `models/` and `reports/`; `mlflow.db` and `venv/` are ignored by `.gitignore`).
2. In Render, choose **New → Blueprint** and select your repo.
3. Render reads `render.yaml` and deploys both `churn-prediction-api` (health check `/health`) and `churn-prediction-dashboard` (health check `/_stcore/health`).

### Option 2: Railway

1. Push this repository to GitHub and create a new Railway project from the repo.
2. Service 1 (**API**): Railway detects `Dockerfile` automatically; set health check path to `/health`.
3. Service 2 (**Dashboard**): Add a second service from the same repo and override the start command to:
   `sh -c "streamlit run app/dashboard.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true"`

## Reproducing Training & Analysis

Install dev dependencies (`pip install -r requirements-dev.txt`) and run from the repository root:

```bash
python -m src.experiments
python -m src.experiments_fe
python -m src.tune --trials 40 --device cpu
python -m src.finalize
python -m src.evaluate
python -m src.explain
python -m src.make_sample
```

## Tests

```bash
python -m unittest discover -s tests -v
```
