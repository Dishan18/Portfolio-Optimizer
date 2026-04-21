# src/data_fetch.py

import os
import pandas as pd
import numpy as np
import yfinance as yf
from typing import List
 
NIFTY50 = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", 
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", 
    "BEL.NS", "BHARTIARTL.NS", "CIPLA.NS", "COALINDIA.NS", 
    "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS", 
    "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS", 
    "HINDUNILVR.NS", "ICICIBANK.NS", "ITC.NS", "INFY.NS", 
    "INDIGO.NS", "JSWSTEEL.NS", "JIOFIN.NS", "KOTAKBANK.NS", 
    "LT.NS", "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS", 
    "NTPC.NS", "NESTLEIND.NS", "ONGC.NS", "POWERGRID.NS", 
    "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS", "SBIN.NS", 
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TMPV.NS", 
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "TRENT.NS", 
    "ULTRACEMCO.NS", "WIPRO.NS"
]
def ensure_dirs():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

def fetch_daily(symbol: str, period: str = "10y") -> pd.DataFrame:
    """
    Fetch daily data using yfinance.
    """
    df = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True, 
        progress=False
    )
    if df.empty:
        raise ValueError(f"No data for {symbol}")
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })
    df = df[["open", "high", "low", "close", "volume"]]
    df["returns"] = np.log(df["close"] / df["close"].shift(1))
    df.dropna(inplace=True)
    return df

def save_raw(symbol: str, df: pd.DataFrame):
    path = f"data/raw/{symbol}.csv"
    df.to_csv(path)

def build_returns_matrix(symbols: List[str]) -> pd.DataFrame:
    all_returns = []
    for symbol in symbols:
        try:
            print(f"Fetching {symbol}")
            df = fetch_daily(symbol)
            save_raw(symbol, df)
            all_returns.append(df["returns"].rename(symbol))
        except Exception as e:
            print(f"Skipping {symbol}: {e}")
    returns_df = pd.concat(all_returns, axis=1)
    returns_df.dropna(inplace=True)
    returns_df.to_csv("data/processed/returns_matrix.csv")
    return returns_df

if __name__ == "__main__":
    ensure_dirs()
    symbols = NIFTY50
    returns = build_returns_matrix(symbols)
    print(returns.tail())