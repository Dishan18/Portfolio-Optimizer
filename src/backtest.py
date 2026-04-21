import pandas as pd
import numpy as np
import lightgbm as lgb
from tqdm import tqdm
import yfinance as yf
from data_fetch import NIFTY50
from optimize import optimize_portfolio, align_covariance

def load_all_features(symbols):
    dfs = []
    for symbol in symbols:
        df = pd.read_csv(f"data/features/{symbol}_features.csv", index_col=0, parse_dates=True)
        df["symbol"] = symbol
        dfs.append(df)
    combined = pd.concat(dfs)
    combined.index.name = "date"
    return combined

def load_returns():
    return pd.read_csv("data/processed/returns_matrix.csv", index_col=0, parse_dates=True)

def load_cov():
    return pd.read_csv("data/processed/cov_shrinkage.csv", index_col=0)

def load_market():
    df = yf.download("^NSEI", period="15y", interval="1d", progress=False)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df["close"] = df["Close"]
    df["ma200"] = df["close"].rolling(200).mean()
    return df[["close", "ma200"]]

def compute_mu(model, df):
    feature_cols = [
        "ret_5", "ret_10", "ret_20",
        "vol_10", "vol_20",
        "rsi_14", "macd", "macd_signal"
    ]
    X = df[feature_cols]
    scores = model.predict(X)
    return pd.Series(scores, index=df["symbol"])

def backtest():
    model = lgb.Booster(model_file="models/lgbm_model.txt")
    features = load_all_features(NIFTY50)
    returns = load_returns()
    cov = load_cov()
    market = load_market()
    dates = sorted(features.index.unique())
    portfolio_returns = []
    rebalance_step = 5
    for i in tqdm(range(0, len(dates) - 1, rebalance_step)):
        date = dates[i]
        try:
            current = features.loc[date]
            mu = compute_mu(model, current)
            mu = mu.replace([np.inf, -np.inf], np.nan).dropna()
            if len(mu) < 5:
                continue
            cov_aligned = align_covariance(cov, mu)
            cov_aligned = cov_aligned.astype(float)

            if cov_aligned.isnull().values.any():
                continue
            if not np.isfinite(cov_aligned.values).all():
                continue
            weights = optimize_portfolio(mu, cov_aligned)
            port_var = weights.values @ cov_aligned.values @ weights.values
            target_vol = 0.01
            if port_var > 0:
                scale = target_vol / np.sqrt(port_var)
                scale = min(scale, 2.0)
                weights = weights * scale

            for j in range(1, rebalance_step + 1):
                if i + j >= len(dates):
                    break
                next_date = dates[i + j]
                if next_date not in returns.index:
                    continue
                next_ret = returns.loc[next_date]
                next_ret = next_ret[weights.index]
                prev_date = next_date - pd.Timedelta(days=1)
                if prev_date in market.index:
                    mkt = market.loc[prev_date]
                    close = mkt["close"]
                    ma200 = mkt["ma200"]
                    if isinstance(close, pd.Series):
                        close = close.iloc[0]
                    if isinstance(ma200, pd.Series):
                        ma200 = ma200.iloc[0]
                    if pd.isna(ma200):
                        weights_adj = weights
                    elif close < ma200:
                        weights_adj = weights * 0.3
                    else:
                        weights_adj = weights
                else:
                    weights_adj = weights

                port_ret = (weights_adj * next_ret).sum()
                portfolio_returns.append(port_ret)
        except Exception as e:
            print("Error:", e)
            continue
    return pd.Series(portfolio_returns)

def compute_metrics(returns):
    mean = returns.mean()
    std = returns.std()
    sharpe = mean / std * np.sqrt(252) if std != 0 else np.nan
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    max_dd = drawdown.min()
    return sharpe, max_dd

if __name__ == "__main__":
    print("Running backtest...")
    rets = backtest()
    print("Num returns:", len(rets))
    sharpe, max_dd = compute_metrics(rets)
    print("\nResults:")
    print("Sharpe:", sharpe)
    print("Max Drawdown:", max_dd)