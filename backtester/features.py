"""Feature engineering for the backtest + ML model.

`add_features` is the single reusable function used for training, labeling, and
live inference (per the spec). It produces a rich, dependency-free indicator set
(no TA-Lib / pandas_ta). All indicators are trailing (rolling), so they never
look ahead within a day.

`MODEL_FEATURES` is the exact, ordered list of columns the ML models consume.
Training and inference must use this same list/order.
"""
import numpy as np
import pandas as pd

from trading_config import TradingConfig

# Columns fed to the ML regressors, in a fixed order.
MODEL_FEATURES = [
    "atr_pct", "adx", "vol_ratio",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_width", "stoch_k",
    "ema_dist", "ema_cross",
    "ret_1", "ret_5", "ret_10", "ret_15", "ret_30",
    "range_pct", "body",
    "min_since_open", "min_to_close",
]


def resample_to_1min(sec_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-second OHLCV bars to 1-minute bars (labelled at minute start)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = sec_df.resample("1min", label="left", closed="left").agg(agg)
    return out.dropna(subset=["open", "high", "low", "close"])


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    return _true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = _true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def _stoch_k(df: pd.DataFrame, period: int = 14) -> pd.Series:
    ll = df["low"].rolling(period, min_periods=period).min()
    hh = df["high"].rolling(period, min_periods=period).max()
    return 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)


def add_features(min_df: pd.DataFrame, cfg: TradingConfig) -> pd.DataFrame:
    """Attach all indicators used by the strategy and the ML models."""
    df = min_df.copy()

    # core (used by simulator filters)
    df["ema"] = df["close"].ewm(span=cfg.ema_period, adjust=False).mean()
    df["ema_fast"] = df["close"].ewm(span=cfg.ema_fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=cfg.ema_slow, adjust=False).mean()
    df["atr"] = _atr(df, cfg.atr_period)
    df["adx"] = _adx(df, cfg.adx_period)
    df["vol_avg"] = df["volume"].rolling(cfg.volume_avg_period, min_periods=1).mean()
    df["vol_ratio"] = df["volume"] / df["vol_avg"].replace(0, np.nan)

    # model features
    df["atr_pct"] = df["atr"] / df["close"]
    df["rsi"] = _rsi(df["close"], 14)
    macd, sig, hist = _macd(df["close"])
    df["macd"], df["macd_signal"], df["macd_hist"] = macd, sig, hist
    mid = df["close"].rolling(20, min_periods=20).mean()
    std = df["close"].rolling(20, min_periods=20).std()
    df["bb_width"] = (2 * 2 * std) / mid.replace(0, np.nan)
    df["stoch_k"] = _stoch_k(df, 14)
    df["ema_dist"] = (df["close"] - df["ema"]) / df["close"]
    df["ema_cross"] = (df["ema_fast"] - df["ema_slow"]) / df["close"]
    for lag in (1, 5, 10, 15, 30):
        df[f"ret_{lag}"] = df["close"].pct_change(lag)
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["body"] = (df["close"] - df["open"]) / (df["high"] - df["low"]).replace(0, np.nan)

    # time-of-day features
    mins = df.index.hour * 60 + df.index.minute
    open_min = int(cfg.trading_start.split(":")[0]) * 60 + int(cfg.trading_start.split(":")[1])
    close_min = int(cfg.session_close.split(":")[0]) * 60 + int(cfg.session_close.split(":")[1])
    df["min_since_open"] = (mins - open_min).astype(float)
    df["min_to_close"] = (close_min - mins).astype(float)

    return df
