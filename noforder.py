import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
# --- Simulate 2.5 years of daily order-level data across product categories ---
start_date = pd.Timestamp("2023-01-01")
end_date = pd.Timestamp("2025-06-30")
date_range = pd.date_range(start_date, end_date, freq="D")

categories = ["Electronics", "Grocery", "Apparel", "Home & Kitchen", "Beauty"]
base_demand = {"Electronics": 55, "Grocery": 140, "Apparel": 70, "Home & Kitchen": 45, "Beauty": 50}
base_price = {"Electronics": 220, "Grocery": 18, "Apparel": 35, "Home & Kitchen": 60, "Beauty": 25}

# US-style public holidays (simplified, for demo purposes)
holidays = pd.to_datetime([
    "2023-01-01", "2023-07-04", "2023-11-24", "2023-12-25",
    "2024-01-01", "2024-07-04", "2024-11-29", "2024-12-25",
    "2025-01-01", "2025-07-04",
])

# Marketing campaigns: randomly scheduled ~5-day promo bursts
campaign_days = set()
n_campaigns = 25
for _ in range(n_campaigns):
    c_start = start_date + timedelta(days=np.random.randint(0, (end_date - start_date).days - 5))
    for d in range(np.random.randint(3, 6)):
        campaign_days.add(c_start + timedelta(days=d))

rows = []
for cat in categories:
    trend_slope = np.random.uniform(0.01, 0.04)  # slow organic growth
    for i, d in enumerate(date_range):
        dow = d.dayofweek  # 0=Mon
        # weekly seasonality: weekends busier for Grocery/Apparel/Beauty, weekdays for Electronics
        weekly_effect = 1.15 if dow >= 5 else 1.0
        if cat == "Electronics":
            weekly_effect = 1.1 if dow < 5 else 0.9

        # yearly seasonality (holiday shopping season Nov-Dec, summer dip in Aug)
        month = d.month
        yearly_effect = 1.0
        if month in (11, 12):
            yearly_effect = 1.6
        elif month == 8:
            yearly_effect = 0.85

        holiday_boost = 1.8 if d in holidays else 1.0
        campaign_boost = 1.35 if d in campaign_days else 1.0

        trend = 1 + trend_slope * (i / 30.0)  # gradual monthly growth

        # price/discount: discounts randomly applied, deeper around campaigns/holidays
        discount = 0.0
        if d in campaign_days or d in holidays:
            discount = np.round(np.random.uniform(0.10, 0.35), 2)
        elif np.random.rand() < 0.08:
            discount = np.round(np.random.uniform(0.05, 0.15), 2)
        price = round(base_price[cat] * (1 - discount) * np.random.uniform(0.97, 1.03), 2)

        price_elasticity_effect = 1 + discount * 1.2  # discounts pull in more orders

        lam = (base_demand[cat] * trend * weekly_effect * yearly_effect
               * holiday_boost * campaign_boost * price_elasticity_effect)
        lam = max(lam, 1)
        orders = np.random.poisson(lam)

        rows.append({
            "date": d,
            "category": cat,
            "price": price,
            "discount": discount,
            "campaign": int(d in campaign_days),
            "is_holiday": int(d in holidays),
            "orders": orders,
        })

raw_df = pd.DataFrame(rows)

# Inject a few missing values to simulate real-world messiness
missing_idx = raw_df.sample(frac=0.01, random_state=RANDOM_STATE).index
raw_df.loc[missing_idx, "price"] = np.nan

print(raw_df.shape)
raw_df.head()
df = raw_df.copy()

# Handle missing numeric values via category-level median imputation
df["price"] = df.groupby("category")["price"].transform(lambda s: s.fillna(s.median()))

print("Missing values after cleaning:")
print(df.isna().sum())

# Aggregate to daily grain: total orders per day + weighted avg price/discount + any campaign/holiday flag
daily = df.groupby("date").agg(
    orders=("orders", "sum"),
    avg_price=("price", "mean"),
    avg_discount=("discount", "mean"),
    campaign=("campaign", "max"),
    is_holiday=("is_holiday", "max"),
).reset_index()

daily = daily.sort_values("date").reset_index(drop=True)
daily.head()
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(daily["date"], daily["orders"], color="steelblue", linewidth=1)
ax.set_title("Daily Total Orders Over Time")
ax.set_xlabel("Date"); ax.set_ylabel("Orders")
plt.tight_layout(); plt.savefig("eda_trend.png", dpi=110); plt.show()
daily["dow"] = daily["date"].dt.day_name()
order_dow = daily.groupby("dow")["orders"].mean().reindex(
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(x=order_dow.index, y=order_dow.values, ax=ax, palette="viridis")
ax.set_title("Average Orders by Day of Week")
ax.set_ylabel("Avg Orders"); ax.set_xlabel("")
plt.xticks(rotation=30)
plt.tight_layout(); plt.savefig("eda_dow.png", dpi=110); plt.show()
daily["month"] = daily["date"].dt.month
order_month = daily.groupby("month")["orders"].mean()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.boxplot(x="is_holiday", y="orders", data=daily, ax=axes[0], palette="Set2")
axes[0].set_title("Orders: Holiday vs Non-Holiday")
axes[0].set_xticklabels(["No", "Yes"])

sns.boxplot(x="campaign", y="orders", data=daily, ax=axes[1], palette="Set2")
axes[1].set_title("Orders: Campaign vs No Campaign")
axes[1].set_xticklabels(["No", "Yes"])

sns.scatterplot(x="avg_discount", y="orders", data=daily, ax=axes[2], alpha=0.4, color="darkorange")
axes[2].set_title("Orders vs Avg Discount")
plt.tight_layout(); plt.savefig("eda_drivers.png", dpi=110); plt.show()
corr_cols = ["orders", "avg_price", "avg_discount", "campaign", "is_holiday"]
corr = daily[corr_cols].corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Matrix")
plt.tight_layout(); plt.savefig("eda_corr.png", dpi=110); plt.show()
feat = daily.copy()

# Calendar features
feat["day_of_week"] = feat["date"].dt.dayofweek
feat["day_of_month"] = feat["date"].dt.day
feat["week_of_year"] = feat["date"].dt.isocalendar().week.astype(int)
feat["month"] = feat["date"].dt.month
feat["year"] = feat["date"].dt.year
feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)

# Cyclical encoding so the model understands "day 6" is close to "day 0"
feat["dow_sin"] = np.sin(2 * np.pi * feat["day_of_week"] / 7)
feat["dow_cos"] = np.cos(2 * np.pi * feat["day_of_week"] / 7)
feat["month_sin"] = np.sin(2 * np.pi * feat["month"] / 12)
feat["month_cos"] = np.cos(2 * np.pi * feat["month"] / 12)

# Lag features (orders N days ago) -- key for autoregressive signal
for lag in [1, 2, 3, 7, 14]:
    feat[f"orders_lag_{lag}"] = feat["orders"].shift(lag)

# Rolling moving averages / std (using only past data, shifted by 1 to avoid leakage)
for window in [3, 7, 14, 30]:
    feat[f"orders_roll_mean_{window}"] = feat["orders"].shift(1).rolling(window).mean()
    feat[f"orders_roll_std_{window}"] = feat["orders"].shift(1).rolling(window).std()

# Drop rows with NaNs created by lag/rolling windows (first ~30 days)
feat = feat.dropna().reset_index(drop=True)

feature_cols = [c for c in feat.columns if c not in ["date", "orders", "dow"]]
print(f"Total engineered features: {len(feature_cols)}")
feat[["date", "orders"] + feature_cols[:8]].head()


split_idx = int(len(feat) * 0.9)
train_df = feat.iloc[:split_idx]
test_df = feat.iloc[split_idx:]

X_train, y_train = train_df[feature_cols], train_df["orders"]
X_test, y_test = test_df[feature_cols], test_df["orders"]

print(f"Train: {train_df['date'].min().date()} -> {train_df['date'].max().date()}  ({len(train_df)} rows)")
print(f"Test:  {test_df['date'].min().date()} -> {test_df['date'].max().date()}  ({len(test_df)} rows)")
results = {}
predictions = {}

# --- Linear Regression (scaled) ---
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
lr_pipe.fit(X_train, y_train)
predictions["Linear Regression"] = lr_pipe.predict(X_test)

# --- Random Forest ---
rf = RandomForestRegressor(
    n_estimators=300, max_depth=10, min_samples_leaf=2,
    random_state=RANDOM_STATE, n_jobs=-1
)
rf.fit(X_train, y_train)
predictions["Random Forest"] = rf.predict(X_test)

# --- XGBoost ---
xgb = XGBRegressor(
    n_estimators=400, max_depth=5, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=-1
)
xgb.fit(X_train, y_train)
predictions["XGBoost"] = xgb.predict(X_test)

models = {"Linear Regression": lr_pipe, "Random Forest": rf, "XGBoost": xgb}
print("All models trained.")
for name, y_pred in predictions.items():
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}

results_df = pd.DataFrame(results).T.sort_values("RMSE")
results_df.style.format("{:.3f}")
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df["date"], y_test.values, label="Actual", color="black", linewidth=1.8)
colors = {"Linear Regression": "tab:orange", "Random Forest": "tab:green", "XGBoost": "tab:blue"}
for name, y_pred in predictions.items():
    ax.plot(test_df["date"], y_pred, label=f"Predicted ({name})", linestyle="--",
            color=colors[name], linewidth=1.3, alpha=0.85)
ax.set_title("Actual vs. Predicted Daily Orders (Test Period)")
ax.set_xlabel("Date"); ax.set_ylabel("Orders")
ax.legend()
plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=110); plt.show()
# Zoom in on the best model
best_pred = predictions[best_model_name]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_df["date"], y_test.values, label="Actual", color="black", linewidth=1.8)
ax.plot(test_df["date"], best_pred, label=f"Predicted ({best_model_name})",
        color="tab:blue", linewidth=1.6)
ax.fill_between(test_df["date"], y_test.values, best_pred, color="tab:blue", alpha=0.12)
ax.set_title(f"Best Model ({best_model_name}): Actual vs Predicted")
ax.set_xlabel("Date"); ax.set_ylabel("Orders")
ax.legend()
plt.tight_layout(); plt.savefig("best_model_actual_vs_predicted.png", dpi=110); plt.show()
tree_model = xgb if best_model_name == "XGBoost" else (rf if best_model_name == "Random Forest" else None)

if tree_model is not None:
    importances = pd.Series(tree_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=importances.values, y=importances.index, ax=ax, palette="flare")
    ax.set_title(f"Top 15 Feature Importances ({best_model_name})")
    ax.set_xlabel("Importance")
    plt.tight_layout(); plt.savefig("feature_importance.png", dpi=110); plt.show()
else:
    print("Best model is Linear Regression; inspect coefficients instead of tree importances:")
    coefs = pd.Series(lr_pipe.named_steps["model"].coef_, index=feature_cols).sort_values(key=abs, ascending=False).head(15)
    print(coefs)
import joblib

final_model = models[best_model_name]
joblib.dump(final_model, "best_orders_model.pkl")
joblib.dump(feature_cols, "model_feature_columns.pkl")

print(f"Saved: best_orders_model.pkl ({best_model_name})")
print(f"Saved: model_feature_columns.pkl ({len(feature_cols)} features)")

# Example: how to load & score new data at inference time
loaded_model = joblib.load("best_orders_model.pkl")
loaded_features = joblib.load("model_feature_columns.pkl")
sample_pred = loaded_model.predict(X_test[loaded_features].iloc[:5])
print("Sample predictions on 5 held-out rows:", np.round(sample_pred, 1))






