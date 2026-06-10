"""Triple-barrier-style label generation for the TP/SL regression models.

Instead of labeling fixed ATR barriers (which a model can't usefully learn — it
would just reproduce the ATR), we label the *realized forward excursions*:

  For each 1-minute bar i (potential entry at close C_i), look forward up to
  `horizon` bars within the same trading day (and not past trading_end):

    up_mult   = (max future high - C_i) / ATR_i     # how far price ran UP
    down_mult = (C_i - min future low)  / ATR_i     # how far price ran DOWN

These are the regression targets. They are volatility-normalized (in ATR units)
so they are stationary across price levels and regimes. At inference the model
predicts up_mult / down_mult, which become the TP/SL levels:

    long : TP = C + up*ATR,   SL = C - down*ATR
    short: TP = C - down*ATR, SL = C + up*ATR

This is a genuine forecast of where price is likely to go — the predictive edge
that fixed barriers lack.
"""
import numpy as np
import pandas as pd

from features import MODEL_FEATURES
from trading_config import TradingConfig


def _hms_to_min(hms: str) -> int:
    h, m, _ = (int(x) for x in hms.split(":"))
    return h * 60 + m


def make_excursion_labels(
    feat_df: pd.DataFrame, cfg: TradingConfig, horizon: int = 30
) -> pd.DataFrame:
    """Return feat_df with up_mult / down_mult target columns appended.

    Operates per trading day so the forward window never crosses days, and never
    looks past trading_end (entries there would be force-exited anyway).
    """
    trading_end_min = _hms_to_min(cfg.trading_end)
    out_frames = []

    for _, day in feat_df.groupby(feat_df.index.normalize()):
        day = day.sort_index()
        high = day["high"].to_numpy(dtype=np.float64)
        low = day["low"].to_numpy(dtype=np.float64)
        close = day["close"].to_numpy(dtype=np.float64)
        atr = day["atr"].to_numpy(dtype=np.float64)
        mins = (day.index.hour * 60 + day.index.minute).to_numpy()
        n = len(day)

        up = np.full(n, np.nan)
        dn = np.full(n, np.nan)

        for i in range(n):
            if mins[i] >= trading_end_min:
                continue
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            j_end = min(i + horizon, n - 1)
            # clip the window so it does not extend past trading_end
            js = i + 1
            je = j_end
            if js > je:
                continue
            # mask out bars at/after trading_end
            valid = mins[js : je + 1] < trading_end_min
            if not valid.any():
                continue
            win_high = high[js : je + 1][valid]
            win_low = low[js : je + 1][valid]
            up[i] = (win_high.max() - close[i]) / a
            dn[i] = (close[i] - win_low.min()) / a

        day = day.copy()
        day["up_mult"] = np.clip(up, 0.0, None)
        day["down_mult"] = np.clip(dn, 0.0, None)
        out_frames.append(day)

    return pd.concat(out_frames).sort_index()


def build_training_table(
    feat_df: pd.DataFrame, cfg: TradingConfig, horizon: int = 30
) -> pd.DataFrame:
    """Features + targets, with rows that lack features or labels dropped."""
    labeled = make_excursion_labels(feat_df, cfg, horizon=horizon)
    cols = MODEL_FEATURES + ["up_mult", "down_mult"]
    table = labeled[cols].replace([np.inf, -np.inf], np.nan).dropna()
    return table
