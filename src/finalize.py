import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor, clean, load_config, load_data, split_xy
from src.model_io import load_pipeline, save_pipeline

cfg = load_config()
seed = cfg["train"]["random_state"]
df = clean(load_data(cfg), cfg)
X, y = split_xy(df, cfg)
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=cfg["train"]["test_size"], stratify=y, random_state=seed)
with open("models/best_params.json", encoding="utf-8") as f:
    best = json.load(f)

fresh = Pipeline([
    ("prep", build_preprocessor(X_train, cfg)),
    ("clf", XGBClassifier(**best, tree_method="hist", device="cpu", n_jobs=-1, random_state=seed)),
])
fresh.fit(X_train, y_train)

save_pipeline(fresh)
reloaded = load_pipeline()

s = X_train.sample(5000, random_state=seed)      # training sample, test set untouched
p_fresh = fresh.predict_proba(s)[:, 1]
p_new = reloaded.predict_proba(s)[:, 1]

print("Actual churn rate (train)       :", round(y_train.mean(), 3))
print("Mean predicted, fresh model     :", round(p_fresh.mean(), 3))
print("Mean predicted, reloaded JSON   :", round(p_new.mean(), 3))
print("Max |fresh - reloaded|          :", float(np.abs(p_fresh - p_new).max()))

old_path = Path("models/xgb_tuned.joblib")
if old_path.exists():
    old = joblib.load(old_path)
    p_old = old.predict_proba(s)[:, 1]
    print("Mean predicted, old pickle      :", round(p_old.mean(), 3))
    print("Rank correlation old vs fresh   :", round(float(np.corrcoef(p_old, p_fresh)[0, 1]), 3))