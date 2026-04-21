import os
import pandas as pd
import numpy as np
from typing import List
from data_fetch import NIFTY50

def ensure_dirs():
    os.makedirs("data/labels", exist_ok=True)

def load_raw(symbol: str) -> pd.DataFrame:
    path = f"data/raw/{symbol}.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df

def compute_future_returns(df: pd.DataFrame, horizon: int = 30) -> pd.Series:
    """
    Compute forward log return over horizon H:
    r_{t→t+H} = log(P_{t+H} / P_t)
    """
    future_price = df["close"].shift(-horizon)
    future_return = np.log(future_price / df["close"])
    return future_return

def build_labels(symbols: List[str], horizon: int = 30):
    ensure_dirs()
    all_labels = []
    for symbol in symbols:
        print(f"Labeling {symbol}...")
        try:
            df = load_raw(symbol)
            df["future_return"] = compute_future_returns(df, horizon)
            label_df = df[["future_return"]].copy()
            label_df["symbol"] = symbol
            all_labels.append(label_df)
        except Exception as e:
            print(f"Skipping {symbol}: {e}")
    combined = pd.concat(all_labels)
    combined.dropna(inplace=True)
    combined["rank"] = combined.groupby(level=0)["future_return"].rank(ascending=False)
    combined["rank_norm"] = combined.groupby(level=0)["rank"].transform(
        lambda x: (x - 1) / (len(x) - 1)
    )
    combined.to_csv("data/labels/labels.csv", index_label="date")
    return combined
if __name__ == "__main__":
    labels = build_labels(NIFTY50, horizon=30)
    print(labels.head())