import pandas as pd

from src.features import clean, load_config, load_data

cfg = load_config()
df = clean(load_data(cfg), cfg)

print("Churn by equipment age (days):")
bins = [-1, 100, 200, 280, 300, 320, 400, 600, 800, 3000]
print(df.groupby(pd.cut(df["CurrentEquipmentDays"], bins), observed=True)["Churn"]
        .agg(["mean", "count"]).round(3).to_string())

print("\nChurn by MonthsInService (30 = 30 or more):")
print(df.groupby(df["MonthsInService"].clip(upper=30))["Churn"]
        .agg(["mean", "count"]).round(3).to_string())

print("\nChurn when PercChangeMinutes is missing:")
print(df.groupby(df["PercChangeMinutes"].isna())["Churn"].agg(["mean", "count"]).round(3))