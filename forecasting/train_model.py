"""
Trains a Random Forest model to forecast next-day demand per item, using
lag features and rolling averages, the same feature-engineering pattern
used in the Rossmann sales analysis project.

Evaluated with a genuine time-based train/test split (train on the first
~80% of days, test on the most recent ~20%), not a random split, since
this is a forecasting problem.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

df = pd.read_csv("data/sales_transactions.csv", parse_dates=["date"])
df = df.sort_values(["item", "date"]).reset_index(drop=True)

# Feature engineering: lag features and rolling averages, computed per item
def build_features(item_name, group):
    group = group.sort_values("date").copy()
    group["item"] = item_name
    group["day_of_week"] = group["date"].dt.dayofweek
    group["month"] = group["date"].dt.month
    group["lag_1"] = group["units_sold"].shift(1)
    group["lag_7"] = group["units_sold"].shift(7)
    group["rolling_mean_7"] = group["units_sold"].shift(1).rolling(7).mean()
    group["rolling_mean_14"] = group["units_sold"].shift(1).rolling(14).mean()
    return group

df = pd.concat([build_features(name, group) for name, group in df.groupby("item")], ignore_index=True)
df = df.dropna().reset_index(drop=True)

feature_cols = ["day_of_week", "month", "lag_1", "lag_7", "rolling_mean_7", "rolling_mean_14"]

# One-hot encode item so a single model can forecast any item
df_encoded = pd.get_dummies(df, columns=["item"], prefix="item")
item_dummy_cols = [c for c in df_encoded.columns if c.startswith("item_")]
feature_cols_full = feature_cols + item_dummy_cols

# Time-based split: last 20% of dates held out for testing
cutoff_date = df["date"].quantile(0.8, interpolation="nearest")
train = df_encoded[df_encoded["date"] <= cutoff_date]
test = df_encoded[df_encoded["date"] > cutoff_date]

X_train, y_train = train[feature_cols_full], train["units_sold"]
X_test, y_test = test[feature_cols_full], test["units_sold"]

model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Naive baseline for comparison: predict yesterday's value (lag_1)
naive_mae = mean_absolute_error(y_test, test["lag_1"])
naive_rmse = np.sqrt(mean_squared_error(y_test, test["lag_1"]))

print(f"Train size: {len(train)}, Test size: {len(test)}")
print(f"\nRandom Forest -- MAE: {mae:.2f}, RMSE: {rmse:.2f}")
print(f"Naive (yesterday's value) -- MAE: {naive_mae:.2f}, RMSE: {naive_rmse:.2f}")
print(f"Improvement over naive baseline: {(1 - mae/naive_mae)*100:.1f}% lower MAE")

# Save model + feature column list + item list for the agent tools to use
joblib.dump({
    "model": model,
    "feature_cols": feature_cols,
    "item_dummy_cols": item_dummy_cols,
    "items": sorted(df["item"].unique().tolist()),
}, "forecasting/demand_model.pkl")
print("\nSaved model to forecasting/demand_model.pkl")

# Feature importance chart
importances = pd.Series(model.feature_importances_, index=feature_cols_full).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
importances.plot(kind="barh")
plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances (Demand Forecasting Model)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", bbox_inches="tight")
plt.close()

# Actual vs predicted for one item (Chicken Breast) over the test period, for the README
sample_item = "Chicken Breast"
sample_test = test[test[f"item_{sample_item}"] == True].sort_values("date") if f"item_{sample_item}" in test.columns else None
if sample_test is not None and len(sample_test) > 0:
    sample_pred = model.predict(sample_test[feature_cols_full])
    plt.figure(figsize=(10, 4.5))
    plt.plot(sample_test["date"], sample_test["units_sold"], label="Actual", marker="o", markersize=3)
    plt.plot(sample_test["date"], sample_pred, label="Predicted", marker="x", markersize=3)
    plt.title(f"Actual vs Predicted Daily Demand: {sample_item} (test period)")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("results/actual_vs_predicted_chicken.png", bbox_inches="tight")
    plt.close()

print("Saved charts to results/")
