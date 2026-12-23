import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor, clean, load_config, load_data, split_xy

RETENTION = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]


def make_model(kind, X, y, cfg, indicators=True, weight=True):
    prep = build_preprocessor(X, cfg, add_indicator=indicators)
    seed = cfg["train"]["random_state"]
    if kind == "lr":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced" if weight else None)
    elif kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=seed,
            class_weight="balanced_subsample" if weight else None)
    else:
        spw = (1 - y.mean()) / y.mean() if weight else 1.0
        clf = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
            n_jobs=-1, random_state=seed)
    return Pipeline([("prep", prep), ("clf", clf)])


def cv_eval(kind, df, cfg, clean_on=True, indicators=True, weight=True, drop=()):
    c = copy.deepcopy(cfg)
    c["features"]["drop_cols"] = list(drop)
    d = clean(df, c) if clean_on else df
    X, y = split_xy(d, c)
    skf = StratifiedKFold(5, shuffle=True, random_state=cfg["train"]["random_state"])
    scores = []
    for tr, va in skf.split(X, y):
        m = make_model(kind, X.iloc[tr], y.iloc[tr], c, indicators, weight)
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        yv = y.iloc[va].values
        n = len(yv) // 10
        lift = yv[np.argsort(-p)[:n]].mean() / yv.mean()
        scores.append((roc_auc_score(yv, p), average_precision_score(yv, p), lift))
    mean, std = np.mean(scores, axis=0), np.std(scores, axis=0)
    return {"ROC-AUC": f"{mean[0]:.3f} ± {std[0]:.3f}",
            "PR-AUC": f"{mean[1]:.3f}",
            "Lift@10%": f"{mean[2]:.2f}"}


if __name__ == "__main__":
    cfg = load_config()
    df = load_data(cfg)
    # Hold out the test set and never touch it here
    df_train, _ = train_test_split(
        df, test_size=cfg["train"]["test_size"], stratify=df[cfg["data"]["target"]],
        random_state=cfg["train"]["random_state"])

    runs = {
        "LR  | full pipeline":        dict(kind="lr"),
        "RF  | full pipeline":        dict(kind="rf"),
        "XGB | full pipeline":        dict(kind="xgb"),
        "LR  | no cleaning":          dict(kind="lr", clean_on=False),
        "XGB | no cleaning":          dict(kind="xgb", clean_on=False),
        "LR  | no missing flags":     dict(kind="lr", indicators=False),
        "XGB | no missing flags":     dict(kind="xgb", indicators=False),
        "LR  | no class weights":     dict(kind="lr", weight=False),
        "XGB | no class weights":     dict(kind="xgb", weight=False),
        "LR  | drop Retention cols":  dict(kind="lr", drop=RETENTION),
        "XGB | drop Retention cols":  dict(kind="xgb", drop=RETENTION),
    }

    rows = {}
    for name, kw in runs.items():
        print("running:", name, flush=True)
        rows[name] = cv_eval(df=df_train, cfg=cfg, **kw)

    result = pd.DataFrame(rows).T
    print("\n", result.to_string())
    result.to_csv("models/experiment_results.csv")