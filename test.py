# test.py

import pandas as pd
import numpy as np


print("Loading weights...")
weights = pd.read_csv("outputs/weights.csv", index_col=0)["0"]

print("\n--- WEIGHTS CHECK ---")

# 1. Sum of weights
print("Sum of weights:", weights.sum())

# 2. Non-negative check
print("All weights >= 0:", (weights >= 0).all())

# 3. Max weight constraint
print("Max weight:", weights.max())

# 4. Number of active stocks
active = weights[weights > 1e-4]
print("Number of active stocks:", len(active))

print("\nTop weights:")
print(weights.sort_values(ascending=False).head(10))


print("\nLoading covariance...")
cov = pd.read_csv("data/processed/cov_shrinkage.csv", index_col=0)

# 5. Correlation sanity (selected stocks)
selected = active.index

print("\n--- CORRELATION CHECK (selected stocks) ---")
# convert covariance → correlation
std = np.sqrt(np.diag(cov.values))
corr_matrix = cov.values / np.outer(std, std)

corr = pd.DataFrame(corr_matrix, index=cov.index, columns=cov.columns)
corr = corr.loc[selected, selected]
print(corr)

print("\nAverage correlation:",
      corr.values[np.triu_indices_from(corr.values, k=1)].mean())


print("\nLoading mu (scores)...")
# Optional: recompute mu quickly
import lightgbm as lgb

model = lgb.Booster(model_file="models/lgbm_model.txt")

features = []
symbols = selected.tolist()

for symbol in symbols:
    df = pd.read_csv(f"data/features/{symbol}_features.csv", index_col=0, parse_dates=True)
    latest = df.iloc[-1]
    latest["symbol"] = symbol
    features.append(latest)

features_df = pd.DataFrame(features)

feature_cols = [
    "ret_5", "ret_10", "ret_20",
    "vol_10", "vol_20",
    "rsi_14", "macd", "macd_signal"
]

X = features_df[feature_cols]
mu = model.predict(X)

mu_series = pd.Series(mu, index=symbols)

print("\n--- MU CHECK ---")
print(mu_series.sort_values(ascending=False))


print("\n--- FINAL STATUS ---")

if abs(weights.sum() - 1) < 1e-6:
    print("✔ Sum constraint OK")
else:
    print("✘ Sum constraint FAILED")

if (weights >= 0).all():
    print("✔ Non-negative constraint OK")
else:
    print("✘ Negative weights present")

if weights.max() <= 0.2 + 1e-6:
    print("✔ Max weight constraint OK")
else:
    print("✘ Max weight exceeded")

if len(active) >= 5:
    print("✔ Reasonable diversification")
else:
    print("✘ Too concentrated")