import copy

import pandas as pd
from sklearn.model_selection import train_test_split

from src.experiments import cv_eval
from src.features import load_config, load_data

cfg = load_config()
df = load_data(cfg)
df_train, _ = train_test_split(
    df, test_size=cfg["train"]["test_size"], stratify=df[cfg["data"]["target"]],
    random_state=cfg["train"]["random_state"])   # test set untouched

variants = {
    "baseline (no new features)": [],
    "+ usage_ratios": ["usage_ratios"],
    "+ call_quality": ["call_quality"],
    "+ lifecycle": ["lifecycle"],
    "+ all three": ["usage_ratios", "call_quality", "lifecycle"],
}

rows = {}
for kind in ["lr", "xgb"]:
    for name, groups in variants.items():
        c = copy.deepcopy(cfg)
        c["features"]["engineered"] = groups
        label = f"{kind.upper():3s} | {name}"
        print("running:", label, flush=True)
        rows[label] = cv_eval(kind, df_train, c, weight=False)

result = pd.DataFrame(rows).T
print("\n", result.to_string())
result.to_csv("models/experiment_fe_results.csv")