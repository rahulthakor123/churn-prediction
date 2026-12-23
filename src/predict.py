import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import clean, load_config
from src.model_io import load_pipeline

MEDIUM_CUTOFF = 0.30


def prepare_frame(df: pd.DataFrame, model, cfg: dict) -> pd.DataFrame:
    input_cols = list(model.prep.feature_names_in_)
    transformers = {name: cols for name, _, cols in model.prep.transformers_}
    num_cols = transformers["num"]
    cat_cols = transformers["low"] + transformers["high"]

    row = df.reindex(columns=input_cols).copy()
    row[num_cols] = row[num_cols].apply(pd.to_numeric, errors="coerce")
    row[cat_cols] = row[cat_cols].astype(object).where(row[cat_cols].notna(), "Unknown")
    return clean(row, cfg)


def describe_feature(name: str):
    kind, _, rest = name.partition("__")
    if rest.startswith("missingindicator_"):
        return rest.replace("missingindicator_", "") + " (value missing)", None
    if kind == "low":
        return rest, None
    return rest, rest


def _to_py(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def score_dataframe(df: pd.DataFrame, model, cfg: dict, threshold: float, top_k: int = 0) -> pd.DataFrame:
    id_col = cfg["data"]["id_col"]
    X = prepare_frame(df, model, cfg)
    Xt = model.prep.transform(X)
    probs = model.clf.predict_proba(Xt)[:, 1]

    out = pd.DataFrame({
        "churn_probability": np.round(probs, 4),
        "risk_tier": [
            "high" if p >= threshold else "medium" if p >= MEDIUM_CUTOFF else "low"
            for p in probs
        ],
        "contact_recommended": probs >= threshold,
        "threshold": threshold,
    })
    if id_col in df.columns:
        out.insert(0, id_col, df[id_col].values)

    if top_k > 0:
        import shap

        explainer = shap.TreeExplainer(model.clf)
        sv_all = explainer.shap_values(Xt)
        reasons_col = []
        for row_idx in range(len(Xt)):
            sv = sv_all[row_idx]
            reasons = []
            for feat_idx in np.argsort(-np.abs(sv))[:top_k]:
                label, raw_col = describe_feature(Xt.columns[feat_idx])
                reasons.append({
                    "feature": label,
                    "value": _to_py(X.iloc[row_idx][raw_col]) if raw_col in X.columns else None,
                    "shap": round(float(sv[feat_idx]), 3),
                    "effect": "raises risk" if sv[feat_idx] > 0 else "lowers risk",
                })
            reasons_col.append(reasons)
        out["top_reasons"] = reasons_col
    return out


def _load_json_records(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "features" in payload and isinstance(payload["features"], dict):
        return pd.DataFrame([payload["features"]])
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    if isinstance(payload, list):
        rows = [item["features"] if isinstance(item, dict) and "features" in item else item for item in payload]
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported JSON format in {path}")


def main():
    parser = argparse.ArgumentParser(description="Score customers using the trained churn model.")
    parser.add_argument("--input", required=True, help="Path to input .json, .csv, or .zip CSV file.")
    parser.add_argument("--output", help="Optional path to write predictions (.json or .csv).")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML.")
    parser.add_argument("--models", default="models", help="Directory containing prep.joblib, xgb_model.json, threshold.json.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of SHAP reasons per JSON record (0 disables SHAP).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models_dir = Path(args.models)
    model = load_pipeline(str(models_dir))
    with open(models_dir / "threshold.json", encoding="utf-8") as f:
        threshold = json.load(f)["threshold"]

    inp = Path(args.input)
    if inp.suffix.lower() == ".json":
        df = _load_json_records(inp)
        scored = score_dataframe(df, model, cfg, threshold, top_k=max(args.top_k, 0))
        records = scored.to_dict(orient="records")
        result = records[0] if len(records) == 1 else records
        text = json.dumps(result, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
            print(f"Saved predictions to {args.output}")
        else:
            print(text)
    else:
        df = pd.read_csv(inp)
        scored = score_dataframe(df, model, cfg, threshold, top_k=0)
        if args.output:
            scored.to_csv(args.output, index=False)
            print(f"Saved {len(scored)} predictions to {args.output}")
        else:
            print(scored.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
