import json

from sklearn.model_selection import train_test_split

from src.features import clean, load_config, load_data, split_xy
from src.model_io import load_pipeline

cfg = load_config()
raw = load_data(cfg)
X, y = split_xy(clean(raw, cfg), cfg)
_, X_test, _, _ = train_test_split(
    X, y, test_size=cfg["train"]["test_size"], stratify=y,
    random_state=cfg["train"]["random_state"])

p = load_pipeline().predict_proba(X_test)[:, 1]
raw_test = raw.loc[X_test.index].drop(columns=[cfg["data"]["target"], cfg["data"]["id_col"]])

for name, pos in [("high", p.argmax()), ("low", p.argmin())]:
    rec = json.loads(raw_test.iloc[[pos]].to_json(orient="records"))[0]
    json.dump({"features": rec}, open(f"reports/sample_{name}.json", "w"), indent=2)
    print(name, "risk customer, model score:", round(float(p[pos]), 3))