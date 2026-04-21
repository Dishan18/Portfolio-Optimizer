import pandas as pd
import lightgbm as lgb
from sklearn.covariance import LedoitWolf

from src.optimize import optimize_portfolio
from src.data_fetch import NIFTY50, fetch_daily, save_raw
from src.features import build_features_for_stock, save_features

MODEL_PATH = "models/lgbm_model.txt"


def get_portfolio(use_nifty50=True, extra_tickers=None, n=10):
    if extra_tickers is None:
        extra_tickers = []

    # -----------------------------
    # 1. BUILD TICKER UNIVERSE
    # -----------------------------
    tickers = []

    if use_nifty50:
        tickers.extend(NIFTY50)

    tickers.extend(extra_tickers)

    # normalize tickers
    cleaned = []
    for t in tickers:
        t = t.strip().upper()
        if not t.endswith(".NS"):
            t += ".NS"
        cleaned.append(t)

    tickers = list(set(cleaned))

    # -----------------------------
    # 2. LOAD MODEL
    # -----------------------------
    model = lgb.Booster(model_file=MODEL_PATH)

    # -----------------------------
    # 3. LOAD / BUILD FEATURES
    # -----------------------------
    dfs = []

    for symbol in tickers:
        path = f"data/features/{symbol}_features.csv"

        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)

            if len(df) < 200:
                print(f"Skipping {symbol}: not enough data ({len(df)} rows)")
                continue

            latest_date = df.index.max()
            today = pd.Timestamp.today().normalize()

            if pd.isna(latest_date) or (today - latest_date).days >= 1:
                raise ValueError("Outdated")

        except:
            try:
                raw = fetch_daily(symbol)
                save_raw(symbol, raw)

                df = build_features_for_stock(raw)

                if len(df) < 200:
                    print(f"Skipping {symbol}: not enough data after fetch")
                    continue

                save_features(symbol, df)

            except Exception as e:
                print(f"Feature build failed for {symbol}: {e}")
                continue

        df["symbol"] = symbol
        dfs.append(df.iloc[-1])

    features = pd.DataFrame(dfs)

    if features.empty:
        return {"balanced_portfolio": [], "top_returns": []}

    # -----------------------------
    # 4. BUILD RETURNS MATRIX
    # -----------------------------
    returns_list = []

    for symbol in features["symbol"]:
        try:
            raw_path = f"data/raw/{symbol}.csv"
            df_raw = pd.read_csv(
                raw_path,
                index_col=0,
                parse_dates=True
            )
            df_raw = df_raw.dropna()

            # detect close column
            price_col = None
            for col in df_raw.columns:
                if col.lower() == "close":
                    price_col = col
                    break

            if price_col is None:
                continue

            # ensure numeric
            df_raw[price_col] = pd.to_numeric(df_raw[price_col], errors="coerce")
            df_raw = df_raw.dropna(subset=[price_col])

            returns = df_raw[price_col].pct_change().dropna()
            returns.name = symbol

            returns_list.append(returns)

        except Exception as e:
            print(f"Return load failed for {symbol}: {e}")
            continue

    if len(returns_list) < 2:
        # fallback → only ML ranking
        feature_cols = [
            "ret_5", "ret_10", "ret_20",
            "vol_10", "vol_20",
            "rsi_14", "macd", "macd_signal"
        ]

        features = features.dropna(subset=feature_cols)

        if features.empty:
            return {"balanced_portfolio": [], "top_returns": []}

        X = features[feature_cols]
        mu = model.predict(X)
        mu = pd.Series(mu, index=features["symbol"])

        mu_norm = (mu - mu.min()) / (mu.max() - mu.min() + 1e-9)

        top_returns = mu.sort_values(ascending=False).head(n)

        return {
            "balanced_portfolio": [],
            "top_returns": [
                {"symbol": s, "weight": 0.0, "score": float(mu_norm[s])}
                for s in top_returns.index
            ]
        }

    # combine returns
    returns_df = pd.concat(returns_list, axis=1)

    # allow partial overlap (important fix)
    returns_df = returns_df.ffill().dropna()

    if returns_df.shape[1] < 2:
        return {"balanced_portfolio": [], "top_returns": []}

    # -----------------------------
    # 5. COVARIANCE (SHRINKAGE)
    # -----------------------------
    lw = LedoitWolf()
    cov_matrix = lw.fit(returns_df.values).covariance_

    cov = pd.DataFrame(
        cov_matrix,
        index=returns_df.columns,
        columns=returns_df.columns
    )

    # -----------------------------
    # 6. COMPUTE MU (EXPECTED RETURNS)
    # -----------------------------
    feature_cols = [
        "ret_5", "ret_10", "ret_20",
        "vol_10", "vol_20",
        "rsi_14", "macd", "macd_signal"
    ]

    features = features.dropna(subset=feature_cols)

    if features.empty:
        return {"balanced_portfolio": [], "top_returns": []}

    X = features[feature_cols]
    mu = model.predict(X)

    mu = pd.Series(mu, index=features["symbol"])
    mu = mu.replace([float("inf"), float("-inf")], pd.NA).dropna()

    if len(mu) == 0:
        return {"balanced_portfolio": [], "top_returns": []}

    # -----------------------------
    # 7. TOP RETURNS (ALL STOCKS)
    # -----------------------------
    top_returns = mu.sort_values(ascending=False).head(n)

    # -----------------------------
    # 8. ALIGN FOR OPTIMIZATION
    # -----------------------------
    common = mu.index.intersection(cov.index)

    mu_opt = mu.loc[common]
    cov = cov.loc[common, common]

    if len(mu_opt) < 2:
        return {
            "balanced_portfolio": [],
            "top_returns": [
                {"symbol": s, "weight": 0.0, "score": float(mu[s])}
                for s in top_returns.index
            ]
        }

    # -----------------------------
    # 9. OPTIMIZE PORTFOLIO
    # -----------------------------
    weights = optimize_portfolio(mu_opt, cov)

    weights[weights < 0] = 0
    weights = weights / weights.sum()

    top = weights.sort_values(ascending=False).head(n)

    # normalize scores
    mu_norm = (mu - mu.min()) / (mu.max() - mu.min() + 1e-9)

    # -----------------------------
    # 10. OUTPUT
    # -----------------------------
    return {
        "balanced_portfolio": [
            {
                "symbol": s,
                "weight": float(top[s]),
                "score": float(mu_norm[s])
            }
            for s in top.index
        ],
        "top_returns": [
            {
                "symbol": s,
                "weight": 0.0,
                "score": float(mu_norm[s])
            }
            for s in top_returns.index
        ]
    }