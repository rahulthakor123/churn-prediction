import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor, clean, load_config, load_data, split_xy

cfg = load_config()
df = clean(load_data(cfg), cfg)
X, y = split_xy(df, cfg)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=cfg["train"]["test_size"],
    stratify=y, random_state=cfg["train"]["random_state"],
)

model = Pipeline([
    ("prep", build_preprocessor(X_train, cfg)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

# Top-decile lift: how much better than random are our 10% highest-risk customers?
n = len(y_test) // 10
top_rate = y_test.values[np.argsort(-proba)[:n]].mean()

print("Features after preprocessing:", model.named_steps["prep"].transform(X_test.head()).shape[1])
print("ROC-AUC :", round(roc_auc_score(y_test, proba), 4))
print("PR-AUC  :", round(average_precision_score(y_test, proba), 4))
print("Top-decile churn rate:", round(top_rate, 3), "| lift:", round(top_rate / y_test.mean(), 2))