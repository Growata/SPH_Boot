"""Train the TP/SL forward-excursion regression models (spec Phase 4).

Trains two XGBoost regressors:
  up_model   -> predicts up_mult   (future up-excursion in ATR units)
  down_model -> predicts down_mult (future down-excursion in ATR units)

Chronological 80/20 split (no shuffling — this is time series). Light random
hyperparameter search with TimeSeriesSplit CV (Optuna not installed, so we use
sklearn's RandomizedSearchCV). Saves models, feature list, and metadata.

Usage
-----
  python train_model.py --train-csv "../datasets/SUZENE_cash_2023-01-01_to_2024-12-31_1minute_data_filled.csv"
  python train_model.py --train-csv "<1m csv>" --horizon 30 --n-iter 15
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from features import MODEL_FEATURES, add_features
from labeling import build_training_table
from trading_config import TradingConfig

MODEL_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

PARAM_DIST = {
    "n_estimators": [200, 300, 400, 600],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TP/SL excursion models")
    p.add_argument("--train-csv", required=True, help="1-minute OHLCV CSV for training.")
    p.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    p.add_argument("--horizon", type=int, default=30, help="Forward bars for labeling.")
    p.add_argument("--test-frac", type=float, default=0.20)
    p.add_argument("--n-iter", type=int, default=15, help="Random search iterations.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_1min(path: str, cfg: TradingConfig) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df.between_time(cfg.trading_start, cfg.session_close)
    return df[["open", "high", "low", "close", "volume"]]


def train_one(name, X_tr, y_tr, X_te, y_te, n_iter, seed):
    base = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    search = RandomizedSearchCV(
        base,
        PARAM_DIST,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=3),
        random_state=seed,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_tr, y_tr)
    model = search.best_estimator_

    pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, pred)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    # baseline = predict the training mean
    base_mae = mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean()))
    print(f"  [{name}] MAE={mae:.4f} RMSE={rmse:.4f}  (mean-baseline MAE={base_mae:.4f})")
    print(f"  [{name}] best params: {search.best_params_}")
    return model, {"mae": mae, "rmse": rmse, "mean_baseline_mae": base_mae,
                   "best_params": search.best_params_}


def main() -> int:
    args = parse_args()
    cfg = TradingConfig()
    os.makedirs(args.model_dir, exist_ok=True)

    print(f"Loading training data: {os.path.basename(args.train_csv)}")
    df = load_1min(args.train_csv, cfg)
    print(f"  rows: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

    print("Building features + labels...")
    feat = add_features(df, cfg)
    table = build_training_table(feat, cfg, horizon=args.horizon)
    print(f"  usable labeled samples: {len(table):,}")

    # chronological split
    split = int(len(table) * (1 - args.test_frac))
    train, test = table.iloc[:split], table.iloc[split:]
    train_end = train.index[-1]
    X_tr = train[MODEL_FEATURES]
    X_te = test[MODEL_FEATURES]
    print(f"  train {len(train):,} (->{train_end})  |  test {len(test):,}")

    print("Training up_model...")
    up_model, up_metrics = train_one(
        "up", X_tr, train["up_mult"], X_te, test["up_mult"], args.n_iter, args.seed)
    print("Training down_model...")
    down_model, down_metrics = train_one(
        "down", X_tr, train["down_mult"], X_te, test["down_mult"], args.n_iter, args.seed)

    # feature importances (top 10)
    fi = sorted(
        zip(MODEL_FEATURES, up_model.feature_importances_), key=lambda x: -x[1]
    )[:10]
    print("  top features (up_model):", ", ".join(f"{k}={v:.3f}" for k, v in fi))

    # ---- save artifacts ----
    joblib.dump(up_model, os.path.join(args.model_dir, "tp_model.pkl"))      # up-excursion
    joblib.dump(down_model, os.path.join(args.model_dir, "sl_model.pkl"))    # down-excursion
    joblib.dump(MODEL_FEATURES, os.path.join(args.model_dir, "feature_columns.pkl"))
    metadata = {
        "train_csv": os.path.basename(args.train_csv),
        "horizon": args.horizon,
        "atr_period": cfg.atr_period,
        "train_end": str(train_end),
        "n_train": len(train),
        "n_test": len(test),
        "feature_columns": MODEL_FEATURES,
        "up_metrics": up_metrics,
        "down_metrics": down_metrics,
        "target": "forward excursion in ATR units (up_mult/down_mult)",
    }
    with open(os.path.join(args.model_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nSaved models + metadata -> {args.model_dir}")
    print("Now backtest out-of-sample:  python run_backtest.py --sim-csv \"<csv>\" --use-model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
