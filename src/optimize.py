import numpy as np
import pandas as pd
import cvxpy as cp
from data_fetch import NIFTY50
import lightgbm as lgb

def load_model():
    model = lgb.Booster(model_file="models/lgbm_model.txt")
    return model

def load_features(symbols):
    dfs = []
    for symbol in symbols:
        path = f"data/features/{symbol}_features.csv"
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df["symbol"] = symbol
        dfs.append(df)
    combined = pd.concat(dfs)
    combined.index.name = "date"
    return combined

def load_covariance():
    cov = pd.read_csv("data/processed/cov_shrinkage.csv", index_col=0)
    return cov

def get_latest_features(features: pd.DataFrame):
    latest_date = features.index.max()
    latest = features.loc[latest_date].copy()
    return latest, latest_date

def compute_mu(model, latest_features):
    feature_cols = [
        "ret_5", "ret_10", "ret_20",
        "vol_10", "vol_20",
        "rsi_14", "macd", "macd_signal"
    ]
    X = latest_features[feature_cols]
    scores = model.predict(X)
    mu = pd.Series(scores, index=latest_features["symbol"])
    return mu

def align_covariance(cov, mu):
    symbols = mu.index
    cov = cov.loc[symbols, symbols]
    return cov

def optimize_portfolio(mu, cov, risk_aversion=0.5, max_weight=0.1):
    n = len(mu)
    w = cp.Variable(n)
    mu_vec = mu.values
    cov_mat = cov.values
    std = np.sqrt(np.diag(cov_mat))
    corr_mat = cov_mat / np.outer(std, std)
    gamma = 0.2
    objective = cp.Maximize(
        mu_vec @ w
        - risk_aversion * cp.quad_form(w, cov_mat)
        - gamma * cp.quad_form(w, corr_mat)
    )
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight
    ]
    problem = cp.Problem(objective, constraints)
    problem.solve()
    weights = pd.Series(w.value, index=mu.index)
    weights[weights < 0] = 0
    weights = weights / weights.sum()
    return weights

if __name__ == "__main__":
    print("Loading model...")
    model = load_model()
    print("Loading features...")
    features = load_features(NIFTY50)
    print("Getting latest features...")
    latest_features, date = get_latest_features(features)
    print(f"Latest date: {date}")
    print("Computing expected returns (mu)...")
    mu = compute_mu(model, latest_features)
    print("Loading covariance...")
    cov = load_covariance()
    print("Aligning covariance...")
    cov = align_covariance(cov, mu)
    print("Optimizing portfolio...")
    weights = optimize_portfolio(mu, cov)
    print("\nTop allocations:")
    print(weights.sort_values(ascending=False).head(10))
    weights.to_csv("outputs/weights.csv", index_label="symbol")