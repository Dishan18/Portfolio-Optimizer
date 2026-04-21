import os
import pandas as pd
import lightgbm as lgb
from typing import List
from data_fetch import NIFTY50

def ensure_dirs():
    os.makedirs("models", exist_ok=True)

def load_features(symbols: List[str]) -> pd.DataFrame:
    dfs = []
    for symbol in symbols:
        path = f"data/features/{symbol}_features.csv"
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df["symbol"] = symbol
        dfs.append(df)
    combined = pd.concat(dfs)
    combined.index.name = "date"
    return combined

def load_labels() -> pd.DataFrame:
    df = pd.read_csv("data/labels/labels.csv", parse_dates=["date"])
    df = df.set_index("date")
    return df

def prepare_dataset(symbols: List[str]):
    features = load_features(symbols)
    labels = load_labels()
    data = features.merge(labels, on=["date", "symbol"], how="inner")
    data.sort_values(["date", "symbol"], inplace=True)
    return data

def train_model(data: pd.DataFrame):
    feature_cols = [
        "ret_5", "ret_10", "ret_20",
        "vol_10", "vol_20",
        "rsi_14", "macd", "macd_signal"
    ]
    X = data[feature_cols]
    y = ((1 - data["rank_norm"]) * 4).round().astype(int)
    print(y.unique())
    group = data.groupby("date").size().values
    train_data = lgb.Dataset(X, label=y, group=group)
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "verbose": -1
    }
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200
    )
    return model

def save_model(model):
    path = "models/lgbm_model.txt"
    model.save_model(path)
    print(f"Model saved to {path}")

if __name__ == "__main__":
    ensure_dirs()
    print("Loading dataset...")
    data = prepare_dataset(NIFTY50)
    print("Training model...")
    model = train_model(data)
    save_model(model)