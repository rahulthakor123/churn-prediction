import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.features import clean, load_config
from src.model_io import load_pipeline

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config(str(ROOT / "config.yaml"))
MODEL = load_pipeline(str(ROOT / "models"))
with open(ROOT / "models" / "threshold.json", encoding="utf-8") as f:
    THRESHOLD = json.load(f)["threshold"]
EXPLAINER = shap.TreeExplainer(MODEL.clf)

INPUT_COLS = list(MODEL.prep.feature_names_in_)
_t = {name: cols for name, _, cols in MODEL.prep.transformers_}
NUM_COLS, CAT_COLS = _t["num"], _t["low"] + _t["high"]
IGNORED = {cfg["data"]["id_col"], cfg["data"]["target"]}
MEDIUM_CUTOFF = 0.30   # roughly the average churn rate; adjust to taste

app = FastAPI(title="Churn Prediction API", version="1.0")


class CustomerRequest(BaseModel):
    features: dict[str, Any]


class Reason(BaseModel):
    feature: str
    value: Any = None
    shap: float
    effect: str


class PredictResponse(BaseModel):
    churn_probability: float
    risk_tier: str
    contact_recommended: bool
    threshold: float
    top_reasons: list[Reason]


def _py(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def _describe(name):
    kind, _, rest = name.partition("__")
    if rest.startswith("missingindicator_"):
        return rest.replace("missingindicator_", "") + " (value missing)", None
    if kind == "low":
        return rest, None          # one-hot column, e.g. CreditRating_5-Low
    return rest, rest              # numeric or high-cardinality column


@app.get("/")
def root():
    return {
        "service": "Churn Prediction API",
        "version": "1.0",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict", response_model=PredictResponse)
def predict(req: CustomerRequest):
    unknown = set(req.features) - set(INPUT_COLS) - IGNORED
    if unknown:
        raise HTTPException(422, f"Unknown fields: {sorted(unknown)}")

    row = pd.DataFrame([req.features]).reindex(columns=INPUT_COLS)
    row[NUM_COLS] = row[NUM_COLS].apply(pd.to_numeric, errors="coerce")
    row[CAT_COLS] = row[CAT_COLS].astype(object).where(row[CAT_COLS].notna(), "Unknown")
    row = clean(row, cfg)

    Xt = MODEL.prep.transform(row)
    p = float(MODEL.clf.predict_proba(Xt)[0, 1])

    sv = EXPLAINER.shap_values(Xt)[0]
    reasons = []
    for i in np.argsort(-np.abs(sv))[:5]:
        label, raw_col = _describe(Xt.columns[i])
        reasons.append(Reason(
            feature=label,
            value=_py(row.iloc[0][raw_col]) if raw_col in row.columns else None,
            shap=round(float(sv[i]), 3),
            effect="raises risk" if sv[i] > 0 else "lowers risk",
        ))

    tier = "high" if p >= THRESHOLD else "medium" if p >= MEDIUM_CUTOFF else "low"
    return PredictResponse(
        churn_probability=round(p, 4), risk_tier=tier,
        contact_recommended=p >= THRESHOLD, threshold=THRESHOLD, top_reasons=reasons)