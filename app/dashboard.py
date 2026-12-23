import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

from src.features import clean, load_config, load_data, split_xy
from src.model_io import load_pipeline
from src.predict import prepare_frame

st.set_page_config(page_title="Churn dashboard", layout="wide")
cfg = load_config()


@st.cache_resource
def get_model():
    m = load_pipeline()
    return m, shap.TreeExplainer(m.clf)


@st.cache_data
def get_data():
    raw = load_data(cfg)
    X, y = split_xy(clean(raw, cfg), cfg)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=cfg["train"]["test_size"], stratify=y,
        random_state=cfg["train"]["random_state"])
    model, _ = get_model()
    p = model.predict_proba(X_test)[:, 1]
    scored = pd.DataFrame({
        "CustomerID": raw.loc[X_test.index, cfg["data"]["id_col"]].values,
        "churn_probability": p,
        "churned": y_test.values,
    }, index=X_test.index)
    return scored, X_test, True


def get_uploaded_data(uploaded_file):
    raw = pd.read_csv(uploaded_file)
    model, _ = get_model()
    X = prepare_frame(raw, model, cfg)
    p = model.predict_proba(X)[:, 1]
    id_col = cfg["data"]["id_col"]
    target_col = cfg["data"]["target"]
    ids = raw[id_col].values if id_col in raw.columns else np.arange(1, len(raw) + 1)
    has_labels = target_col in raw.columns
    if has_labels:
        raw_target = raw[target_col]
        if raw_target.dtype == object:
            churned = (raw_target == cfg["data"]["positive_label"]).astype(int).values
        else:
            churned = pd.to_numeric(raw_target, errors="coerce").fillna(0).astype(int).values
    else:
        churned = np.zeros(len(raw), dtype=int)
    scored = pd.DataFrame({
        "CustomerID": ids,
        "churn_probability": p,
        "churned": churned,
    }, index=X.index)
    return scored, X, has_labels


def get_sample_data():
    rows, ids = [], []
    for label in ("high", "low"):
        sample_path = Path(f"reports/sample_{label}.json")
        if sample_path.exists():
            with open(sample_path, encoding="utf-8") as f:
                rows.append(json.load(f)["features"])
            ids.append(f"sample_{label}_risk")
    if not rows:
        return None, None, False
    model, _ = get_model()
    X = prepare_frame(pd.DataFrame(rows), model, cfg)
    p = model.predict_proba(X)[:, 1]
    scored = pd.DataFrame({
        "CustomerID": ids,
        "churn_probability": p,
        "churned": np.zeros(len(rows), dtype=int),
    }, index=X.index)
    return scored, X, False


def profit_per_1000(y, contact, value, cost, rate):
    tp = int((contact & (y == 1)).sum())
    return (rate * value * tp - cost * int(contact.sum())) / len(y) * 1000


model, explainer = get_model()

# ---------------- Sidebar: data source & business assumptions ----------------
data_path = Path(cfg["data"]["path"])
uploaded = None
if not data_path.exists():
    st.sidebar.header("Data source")
    uploaded = st.sidebar.file_uploader("Upload customer CSV or ZIP", type=["csv", "zip"])

has_labels = False
data_source_label = "held-out customers the model never trained on"
if data_path.exists():
    scored, X_test, has_labels = get_data()
elif uploaded is not None:
    scored, X_test, has_labels = get_uploaded_data(uploaded)
    data_source_label = f"uploaded file ({uploaded.name})"
else:
    scored, X_test, has_labels = get_sample_data()
    data_source_label = "bundled sample customers (upload a CSV/ZIP or mount data/ to score a full dataset)"

biz = cfg["business"]
with open("models/threshold.json", encoding="utf-8") as f:
    default_thr = json.load(f)["threshold"]
st.sidebar.header("Assumptions")
value = st.sidebar.number_input("Value of a saved customer ($)", 0, 5000, int(biz["customer_value"]), step=10)
cost = st.sidebar.number_input("Cost of one retention offer ($)", 0, 1000, int(biz["offer_cost"]), step=5)
rate = st.sidebar.slider("Offer success rate", 0.05, 1.0, float(biz["offer_success_rate"]), 0.05)
thr = st.sidebar.slider("Contact customers above this probability", 0.10, 0.80, float(default_thr), 0.01)
st.sidebar.metric("Break-even precision", f"{cost / (rate * value):.0%}" if rate * value else "n/a")
st.sidebar.caption("A contact pays off only if at least this share of contacted customers really would churn. "
                   "Dollar figures are placeholders, not real company data.")

st.title("Customer churn dashboard")
st.caption(f"Scores {data_source_label}.")

tab1, tab2, tab3 = st.tabs(["At-risk customers", "Customer lookup", "Model report"])

# ---------------- Tab 1: at-risk list ----------------
with tab1:
    if scored is None or scored.empty:
        st.info("No dataset or sample records found. Upload a CSV/ZIP in the sidebar to score customers.")
    else:
        contact = (scored["churn_probability"] >= thr).values
        y = scored["churned"].values
        sel = scored[contact].sort_values("churn_probability", ascending=False)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers to contact", f"{contact.sum():,}")
        c2.metric("Share of customers", f"{contact.mean():.1%}")
        if has_labels:
            c3.metric("Actual churn rate among them", f"{y[contact].mean():.0%}" if contact.any() else "n/a")
            c4.metric("Profit per 1,000 customers", f"${profit_per_1000(y, contact, value, cost, rate):,.0f}")
            st.caption("This is a backtest: churn outcomes are known for these customers. In production they would not be.")
            table = sel.rename(columns={"churned": "actually_churned"}).copy()
        else:
            c3.metric("Actual churn rate", "n/a")
            c4.metric("Profit per 1,000 customers", "n/a")
            st.caption("Churn labels are not included for this data source, so profit backtest metrics are unavailable.")
            table = sel.drop(columns=["churned"]).copy()

        table["churn_probability"] = table["churn_probability"].round(3)
        st.dataframe(table.head(500), hide_index=True)
        st.download_button("Download list as CSV", table.to_csv(index=False), "at_risk_customers.csv", "text/csv")

# ---------------- Tab 2: customer lookup ----------------
with tab2:
    if scored is None or scored.empty:
        st.info("No dataset or sample records found. Upload a CSV/ZIP in the sidebar to inspect individual customers.")
    else:
        ids = scored.sort_values("churn_probability", ascending=False)["CustomerID"].tolist()
        cid = st.selectbox("Customer ID (highest risk first)", ids)
        idx = scored.index[scored["CustomerID"] == cid][0]
        p = float(scored.loc[idx, "churn_probability"])

        a, b, c = st.columns(3)
        a.metric("Churn probability", f"{p:.0%}")
        b.metric("Risk tier", "High" if p >= thr else "Medium" if p >= 0.30 else "Low")
        c.metric("Recommended action", "Contact" if p >= thr else "No action")

        Xt = model.prep.transform(X_test.loc[[idx]])
        sv = explainer.shap_values(Xt)[0]
        top = np.argsort(-np.abs(sv))[:8][::-1]

        labels = []
        for i in top:
            kind, _, rest = Xt.columns[i].partition("__")
            if rest.startswith("missingindicator_"):
                labels.append(rest.replace("missingindicator_", "") + ": no value on record")
            elif kind == "low":
                labels.append(rest.replace("_", " = ", 1))
            else:
                v = X_test.loc[idx, rest]
                labels.append(f"{rest} = {v:.4g}" if isinstance(v, (int, float, np.number)) and pd.notna(v)
                              else f"{rest} = {v}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(labels, sv[top], color=["#d62728" if v > 0 else "#1f77b4" for v in sv[top]])
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Effect on churn risk (log-odds): red raises risk, blue lowers it")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("These are statistical associations in past data, not proven causes.")

# ---------------- Tab 3: model report ----------------
with tab3:
    mpath = Path("reports/test_metrics.json")
    if mpath.exists():
        st.subheader("Final test-set metrics")
        with open(mpath, encoding="utf-8") as f:
            st.json(json.load(f))
    left, right = st.columns(2)
    for col, fpath, cap in [(left, "reports/profit_curve.png", "Profit vs threshold"),
                            (right, "reports/shap_bar.png", "Feature importance (SHAP)")]:
        if Path(fpath).exists():
            col.image(fpath, caption=cap)
