import os
import pandas as pd
import numpy as np
from typing import List

from data_fetch import NIFTY50

def ensure_dirs():
    os.makedirs("data/features", exist_ok=True)

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal

def build_features_for_stock(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)

    features["ret_5"] = df["returns"].rolling(5).sum()
    features["ret_10"] = df["returns"].rolling(10).sum()
    features["ret_20"] = df["returns"].rolling(20).sum()

    features["vol_10"] = df["returns"].rolling(10).std()
    features["vol_20"] = df["returns"].rolling(20).std()

    features["rsi_14"] = compute_rsi(df["close"], 14)

    macd, signal = compute_macd(df["close"])
    features["macd"] = macd
    features["macd_signal"] = signal

    features.dropna(inplace=True)
    return features

def load_raw(symbol: str) -> pd.DataFrame:
    path = f"data/raw/{symbol}.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True, date_format="%Y-%m-%d")
    df = df.apply(pd.to_numeric, errors="coerce")
    return df

def save_features(symbol: str, df: pd.DataFrame):
    path = f"data/features/{symbol}_features.csv"
    df.to_csv(path, index_label="date")

def build_all_features(symbols: List[str]):
    ensure_dirs()
    for symbol in symbols:
        print(f"Processing {symbol}...")
        try:
            df = load_raw(symbol)
            features = build_features_for_stock(df)
            save_features(symbol, features)
        except Exception as e:
            print(f"Skipping {symbol}: {e}")

if __name__ == "__main__":
    symbols = NIFTY50
    build_all_features(symbols)
