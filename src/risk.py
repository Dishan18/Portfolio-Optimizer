import os
import pandas as pd
import numpy as np
from sklearn.covariance import LedoitWolf

def ensure_dirs():
    os.makedirs("data/processed", exist_ok=True)

def load_returns() -> pd.DataFrame:
    path = "data/processed/returns_matrix.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.dropna(inplace=True)
    return df

def compute_sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Standard sample covariance:
    Σ = cov(R)
    """
    return returns.cov()

def compute_shrinkage_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage estimator
    """
    lw = LedoitWolf()
    lw.fit(returns.values)
    cov = lw.covariance_
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)

def save_covariance(cov: pd.DataFrame, name: str):
    path = f"data/processed/{name}.csv"
    cov.to_csv(path)
    print(f"Saved {path}")

if __name__ == "__main__":
    ensure_dirs()
    print("Loading returns...")
    returns = load_returns()
    print("Computing sample covariance...")
    sample_cov = compute_sample_covariance(returns)
    save_covariance(sample_cov, "cov_sample")
    print("Computing shrinkage covariance...")
    shrink_cov = compute_shrinkage_covariance(returns)
    save_covariance(shrink_cov, "cov_shrinkage")