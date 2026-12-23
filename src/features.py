import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(cfg):
    """The only function that changes when we swap in a bigger dataset."""
    d = cfg["data"]
    df = pd.read_csv(d["path"])
    df[d["target"]] = (df[d["target"]] == d["positive_label"]).astype(int)
    return df


def clean(df, cfg):
    """Row-wise fixes only. Nothing here learns from the data, so no leakage."""
    df = df.copy()
    c = cfg["cleaning"]
    for col in c["zero_means_missing"]:
        df[col] = df[col].replace(0, np.nan)
    for col in c["negative_to_nan"]:
        df.loc[df[col] < 0, col] = np.nan
    for col in c["unknown_to_nan"]:
        df[col] = pd.to_numeric(df[col].replace("Unknown", np.nan), errors="coerce")
    groups = cfg["features"].get("engineered", [])
    if groups:
        df = add_features(df, groups)
    return df

def add_features(df, groups):
    """Row-wise feature engineering. Uses no statistics from the data, so there is no leakage."""
    df = df.copy()

    def safe_ratio(num, den):
        return df[num] / (df[den].clip(lower=0) + 1)   # +1 avoids division by zero

    if "usage_ratios" in groups:
        df["MinutesPerDollar"] = safe_ratio("MonthlyMinutes", "TotalRecurringCharge")
        df["OverageShare"] = safe_ratio("OverageMinutes", "MonthlyMinutes")
        df["RevenuePerMinute"] = safe_ratio("MonthlyRevenue", "MonthlyMinutes")

    if "call_quality" in groups:
        calls = (df["PeakCallsInOut"] + df["OffPeakCallsInOut"]).clip(lower=0) + 1
        df["DroppedRate"] = df["DroppedCalls"] / calls
        df["BlockedRate"] = df["BlockedCalls"] / calls

    if "lifecycle" in groups:
        eq = df["CurrentEquipmentDays"]
        df["EquipToTenure"] = eq / (df["MonthsInService"] * 30)
        df["EquipOver300"] = (eq > 300).astype(float).where(eq.notna())
        df["Tenure_10_13"] = df["MonthsInService"].between(10, 13).astype(float)

    return df.replace([np.inf, -np.inf], np.nan)

def split_xy(df, cfg):
    d = cfg["data"]
    drop = [d["target"], d["id_col"]] + cfg["features"]["drop_cols"]
    return df.drop(columns=drop), df[d["target"]]


def build_preprocessor(X, cfg, add_indicator=True):
    high_card = cfg["features"]["high_cardinality"]
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    low_card = [c for c in cat_cols if c not in high_card]

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=add_indicator)),  # adds "was missing" flags
        ("scale", StandardScaler()),
    ])
    low_pipe = OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)
    high_pipe = TargetEncoder(random_state=cfg["train"]["random_state"])  # cross-fitted, so no leakage

    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("low", low_pipe, low_card),
        ("high", high_pipe, high_card),
    ])
    return prep.set_output(transform="pandas")