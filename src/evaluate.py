import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor, clean, load_config, load_data, split_xy
from src.model_io import load_pipeline



cfg = load_config()
seed = cfg["train"]["random_state"]
biz = cfg["business"]


def profit(y, contact):
    """Total profit of contacting the customers where contact == True."""
    tp = np.sum(contact & (y == 1))
    return biz["offer_success_rate"] * biz["customer_value"] * tp - biz["offer_cost"] * contact.sum()


def lift_at_10(y, p):
    n = len(y) // 10
    return y[np.argsort(-p)[:n]].mean() / y.mean()


df = clean(load_data(cfg), cfg)
X, y = split_xy(df, cfg)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=cfg["train"]["test_size"], stratify=y, random_state=seed)
ytr, yte = y_train.values, y_test.values
with open("models/best_params.json", encoding="utf-8") as f:
    best = json.load(f)

# ---- 1) Out-of-fold predictions on the TRAINING set (every row predicted by a model that never saw it)
oof = np.zeros(len(ytr))
skf = StratifiedKFold(5, shuffle=True, random_state=seed)
for tr, va in skf.split(X_train, y_train):
    pipe = Pipeline([
        ("prep", build_preprocessor(X_train.iloc[tr], cfg)),
        ("clf", XGBClassifier(**best, tree_method="hist", device="cpu", n_jobs=-1, random_state=seed)),
    ])
    pipe.fit(X_train.iloc[tr], y_train.iloc[tr])
    oof[va] = pipe.predict_proba(X_train.iloc[va])[:, 1]
print("OOF ROC-AUC:", round(roc_auc_score(ytr, oof), 4))

# ---- 2) Choose the threshold that maximizes profit on the OOF predictions
grid = np.round(np.arange(0.10, 0.80, 0.01), 2)
curve = np.array([profit(ytr, oof >= t) / len(ytr) * 1000 for t in grid])   # profit per 1,000 customers
thr = float(grid[curve.argmax()])
print(f"\nChosen threshold: {thr}  (OOF profit per 1,000 customers: {curve.max():.0f})")
print(f"Contact nobody: 0 | contact everyone: {profit(ytr, np.ones(len(ytr), bool)) / len(ytr) * 1000:.0f}")

plt.figure(figsize=(7, 4))
plt.plot(grid, curve)
plt.axvline(thr, color="red", ls="--", label=f"chosen threshold = {thr}")
plt.axhline(0, color="grey", lw=0.8)
plt.xlabel("Probability threshold for contacting a customer")
plt.ylabel("Profit per 1,000 customers")
plt.title("Expected profit vs threshold (out-of-fold, training data)")
plt.legend(); plt.tight_layout(); plt.savefig("reports/profit_curve.png", dpi=150); plt.close()

# ---- 3) Final test-set evaluation: ONE time
model = load_pipeline()
p = model.predict_proba(X_test)[:, 1]
contact = p >= thr

rng = np.random.default_rng(seed)
boot = []
for _ in range(300):
    idx = rng.integers(0, len(yte), len(yte))
    boot.append(roc_auc_score(yte[idx], p[idx]))

tp = np.sum(contact & (yte == 1))
metrics = {
    "test_roc_auc": round(roc_auc_score(yte, p), 4),
    "test_roc_auc_95ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    "test_pr_auc": round(average_precision_score(yte, p), 4),
    "test_lift_top10pct": round(lift_at_10(yte, p), 3),
    "threshold": thr,
    "share_contacted": round(float(contact.mean()), 3),
    "precision_at_threshold": round(float(tp / max(contact.sum(), 1)), 3),
    "recall_at_threshold": round(float(tp / yte.sum()), 3),
    "profit_per_1000_test": round(profit(yte, contact) / len(yte) * 1000, 1),
    "profit_per_1000_contact_all": round(profit(yte, np.ones(len(yte), bool)) / len(yte) * 1000, 1),
    "base_churn_rate": round(float(yte.mean()), 3),
}
print("\nFINAL TEST RESULTS")
print(json.dumps(metrics, indent=2))

# ---- 4) Are the probabilities honest? Predicted vs actual churn by risk decile
d = pd.DataFrame({"p": p, "y": yte})
d["decile"] = pd.qcut(d["p"], 10, labels=False, duplicates="drop") + 1
print("\nCalibration by risk decile (10 = highest risk):")
print(d.groupby("decile").agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size")).round(3).to_string())

with open("models/threshold.json", "w", encoding="utf-8") as f:
    json.dump({"threshold": thr}, f)
with open("reports/test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved: models/threshold.json, reports/test_metrics.json, reports/profit_curve.png")