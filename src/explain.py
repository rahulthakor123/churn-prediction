import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from src.features import clean, load_config, load_data, split_xy
from src.model_io import load_pipeline

cfg = load_config()
seed = cfg["train"]["random_state"]

df = clean(load_data(cfg), cfg)
X, y = split_xy(df, cfg)
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=cfg["train"]["test_size"], stratify=y, random_state=seed)

model = load_pipeline()
prep, clf = model.named_steps["prep"], model.named_steps["clf"]

# Explain a random sample of the TRAINING data (the test set stays untouched)
sample = X_train.sample(4000, random_state=seed)
Xt = prep.transform(sample)

explainer = shap.TreeExplainer(clf)
sv = explainer.shap_values(Xt)            # values are in log-odds of churn
base = float(np.ravel(explainer.expected_value)[0])

# 1) Global importance table
imp = (pd.Series(np.abs(sv).mean(axis=0), index=Xt.columns)
       .sort_values(ascending=False))
print("Top 15 features by mean |SHAP|:\n", imp.head(15).round(4).to_string())
imp.to_csv("reports/shap_importance.csv")

# 2) Beeswarm and bar plots
shap.summary_plot(sv, Xt, max_display=20, show=False)
plt.tight_layout(); plt.savefig("reports/shap_beeswarm.png", dpi=150); plt.close()

shap.summary_plot(sv, Xt, plot_type="bar", max_display=20, show=False)
plt.tight_layout(); plt.savefig("reports/shap_bar.png", dpi=150); plt.close()

# 3) Dependence plots in RAW units (the model input is scaled, so we plot the original values)
top_raw = [c.split("__", 1)[1] for c in imp.index
           if c.startswith("num__") and "missingindicator" not in c][:4]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, name in zip(axes.ravel(), top_raw):
    j = list(Xt.columns).index("num__" + name)
    x = sample[name].values
    lo, hi = np.nanpercentile(x, [1, 99])      # clip extreme outliers for readability
    ax.scatter(x, sv[:, j], s=4, alpha=0.3)
    ax.set_xlim(lo, hi); ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel(name); ax.set_ylabel("SHAP (log-odds)")
plt.tight_layout(); plt.savefig("reports/shap_dependence.png", dpi=150); plt.close()

# 4) One customer explained: the highest-risk customer in the sample
i = int(np.argmax(sv.sum(axis=1)))
exp = shap.Explanation(values=sv[i], base_values=base,
                       data=Xt.iloc[i].values, feature_names=list(Xt.columns))
shap.plots.waterfall(exp, max_display=12, show=False)
plt.tight_layout(); plt.savefig("reports/shap_waterfall_top_customer.png", dpi=150); plt.close()

print("\nSaved plots to reports/")