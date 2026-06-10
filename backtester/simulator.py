"""1-second bar-by-bar intraday simulation engine (spec Phase 6).

Long + Short, one trade at a time, ATR/model TP-SL barriers, mandatory force
exit at TRADING_END. SL is checked before TP on same-bar conflicts.

Design notes
------------
* Features are computed once per day on the resampled 1-minute series. At any
  second `ts` the engine uses the most recently *completed* 1-minute bar
  (available_from = minute_start + 1 min), so there is no intrabar look-ahead.
* The per-second loop runs on plain numpy arrays (seconds-of-day as ints) for
  speed and to avoid per-iteration pandas overhead.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from charges import equity_intraday_charges
from features import MODEL_FEATURES, add_features, resample_to_1min
from predictors import TPSLPredictor
from trading_config import TradingConfig


def _sod(ts: pd.Timestamp) -> int:
    """Seconds-of-day for an IST timestamp."""
    return ts.hour * 3600 + ts.minute * 60 + ts.second


def _hms_to_sod(hms: str) -> int:
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s


@dataclass
class Trade:
    date: str
    entry_time: str
    entry_price: float
    tgt_level: float
    sl_level: float
    exit_time: str
    exit_price: float
    exit_reason: str          # "TP" | "SL" | "FORCE_EXIT"
    qty: int
    charges: float
    pnl: float
    trade_runtime_mins: float
    trade_runtime_secs: float
    side: str                 # "long" | "short" (not exported, used internally)


def _size_position(cfg: TradingConfig, equity: float, entry: float, sl: float) -> int:
    if not cfg.use_risk_sizing:
        return cfg.default_qty
    risk_amt = cfg.risk_per_trade * equity
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return cfg.default_qty
    qty = int(risk_amt // sl_dist)
    return max(qty, 1)


def iter_day_frames(df: pd.DataFrame, dates):
    """Yield (date, day_df) for each requested date from a datetime-indexed frame."""
    for d in dates:
        day_df = df.loc[d : d + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
        if not day_df.empty:
            yield d, day_df


def run_over_days(
    df: pd.DataFrame,
    dates,
    cfg: TradingConfig,
    predictor: TPSLPredictor,
    start_equity: float,
) -> tuple[List[Trade], float]:
    """Run the simulator across multiple days, carrying equity forward."""
    trades: List[Trade] = []
    equity = start_equity
    for _, day_df in iter_day_frames(df, dates):
        day_trades, equity = simulate_day(day_df, cfg, predictor, equity)
        trades.extend(day_trades)
    return trades, equity


def simulate_day(
    sec_df: pd.DataFrame,
    cfg: TradingConfig,
    predictor: TPSLPredictor,
    start_equity: float,
) -> tuple[List[Trade], float]:
    """Simulate one trading day of 1-second bars. Returns (trades, end_equity)."""
    if sec_df.empty:
        return [], start_equity

    date_str = sec_df.index[0].strftime("%Y-%m-%d")

    # ---- 1-minute features (computed once, trailing only) ----
    min_df = add_features(resample_to_1min(sec_df), cfg)
    if min_df.empty:
        return [], start_equity

    avail_sod = np.array(
        [_sod(ix) + 60 for ix in min_df.index], dtype=np.int64
    )  # minute features usable from the next minute boundary
    atr_arr = min_df["atr"].to_numpy(dtype=np.float64)
    ema_arr = min_df["ema"].to_numpy(dtype=np.float64)
    ema_fast_arr = min_df["ema_fast"].to_numpy(dtype=np.float64)
    ema_slow_arr = min_df["ema_slow"].to_numpy(dtype=np.float64)
    adx_arr = min_df["adx"].to_numpy(dtype=np.float64)
    volr_arr = min_df["vol_ratio"].to_numpy(dtype=np.float64)
    # model feature matrix (used only by ML predictors; cheap to build either way)
    feat_matrix = min_df[MODEL_FEATURES].to_numpy(dtype=np.float64)

    # ---- 1-second arrays ----
    idx = sec_df.index
    o = sec_df["open"].to_numpy(dtype=np.float64)
    h = sec_df["high"].to_numpy(dtype=np.float64)
    l = sec_df["low"].to_numpy(dtype=np.float64)
    c = sec_df["close"].to_numpy(dtype=np.float64)
    sod = np.array([_sod(t) for t in idx], dtype=np.int64)
    n = len(idx)

    no_entry_before = _hms_to_sod(cfg.no_entry_before)
    force_exit_sod = _hms_to_sod(cfg.trading_end)
    min_lookback_sec = cfg.min_lookback_minutes * 60
    session_start = _hms_to_sod(cfg.trading_start)

    trades: List[Trade] = []
    equity = start_equity

    # open-position state
    in_pos = False
    side = ""
    entry_price = tgt = sl = 0.0
    qty = 0
    entry_i = 0
    last_exit_sod = -10**9         # for cooldown
    trades_today = 0               # for max-trades-per-day cap

    for i in range(n):
        t = sod[i]

        if not in_pos:
            # ---- entry evaluation ----
            if t < no_entry_before or t >= force_exit_sod:
                continue
            if (t - session_start) < min_lookback_sec:
                continue
            if cfg.max_trades_per_day is not None and trades_today >= cfg.max_trades_per_day:
                continue
            if (t - last_exit_sod) < cfg.cooldown_seconds:
                continue

            k = int(np.searchsorted(avail_sod, t, side="right")) - 1
            if k < 0:
                continue
            atr = atr_arr[k]
            ema = ema_arr[k]
            ema_fast = ema_fast_arr[k]
            ema_slow = ema_slow_arr[k]
            adx = adx_arr[k]
            volr = volr_arr[k]
            if not np.isfinite(atr) or atr <= 0 or not np.isfinite(ema):
                continue
            if cfg.min_atr_pct > 0 and (atr / c[i]) < cfg.min_atr_pct:
                continue  # too quiet to trade (charges would dominate)
            if cfg.use_adx_filter and (not np.isfinite(adx) or adx <= cfg.adx_threshold):
                continue
            if cfg.use_volume_filter and (
                not np.isfinite(volr) or volr < cfg.volume_spike_ratio
            ):
                continue

            price = c[i]
            bullish = c[i] > o[i]
            bearish = c[i] < o[i]
            up_trend = (not cfg.use_trend_filter) or (
                np.isfinite(ema_fast) and np.isfinite(ema_slow) and ema_fast > ema_slow
            )
            down_trend = (not cfg.use_trend_filter) or (
                np.isfinite(ema_fast) and np.isfinite(ema_slow) and ema_fast < ema_slow
            )

            chosen = None
            # ---- LONG ----
            if cfg.allow_long:
                cand = (
                    (not cfg.use_candle_filter or bullish)
                    and (not cfg.use_ema_filter or price > ema)
                    and up_trend
                )
                if cand:
                    ep = c[i] if cfg.entry_on_close else h[i]
                    tp, s = predictor.predict(ep, atr, "long", feat_matrix[k])
                    rr = (tp - ep) / (ep - s) if (ep - s) > 0 else 0.0
                    pred_mult = (tp - ep) / atr  # predicted favorable excursion (ATR units)
                    if (
                        tp > h[i] and s < l[i]
                        and rr >= cfg.min_rr_ratio
                        and pred_mult >= cfg.min_pred_mult
                    ):
                        chosen = ("long", ep, tp, s)

            # ---- SHORT ----
            if chosen is None and cfg.allow_short:
                cand = (
                    (not cfg.use_candle_filter or bearish)
                    and (not cfg.use_ema_filter or price < ema)
                    and down_trend
                )
                if cand:
                    ep = c[i] if cfg.entry_on_close else l[i]
                    tp, s = predictor.predict(ep, atr, "short", feat_matrix[k])
                    rr = (ep - tp) / (s - ep) if (s - ep) > 0 else 0.0
                    pred_mult = (ep - tp) / atr  # predicted favorable excursion (ATR units)
                    if (
                        tp < l[i] and s > h[i]
                        and rr >= cfg.min_rr_ratio
                        and pred_mult >= cfg.min_pred_mult
                    ):
                        chosen = ("short", ep, tp, s)

            if chosen is None:
                continue

            side, entry_price, tgt, sl = chosen
            qty = _size_position(cfg, equity, entry_price, sl)
            entry_i = i
            in_pos = True
            continue

        # ---- manage open position (exit check every second) ----
        reason = None
        exit_price = c[i]

        if t >= force_exit_sod:
            reason = "FORCE_EXIT"
            exit_price = c[i]
        elif side == "long":
            if l[i] <= sl:               # SL checked first
                reason, exit_price = "SL", sl
            elif h[i] >= tgt:
                reason, exit_price = "TP", tgt
        else:  # short
            if h[i] >= sl:               # SL checked first
                reason, exit_price = "SL", sl
            elif l[i] <= tgt:
                reason, exit_price = "TP", tgt

        # max-hold safeguard (optional)
        if reason is None and cfg.max_hold_minutes is not None:
            if (t - sod[entry_i]) >= cfg.max_hold_minutes * 60:
                reason, exit_price = "FORCE_EXIT", c[i]

        if reason is None:
            continue

        # ---- close the trade ----
        if side == "long":
            charges = equity_intraday_charges(qty, entry_price, exit_price)
            gross = (exit_price - entry_price) * qty
        else:  # short: sell at entry, buy back at exit
            charges = equity_intraday_charges(qty, exit_price, entry_price)
            gross = (entry_price - exit_price) * qty
        pnl = round(gross - charges, 2)
        equity += pnl

        runtime_secs = int(sod[i] - sod[entry_i])
        trades.append(
            Trade(
                date=date_str,
                entry_time=idx[entry_i].strftime("%H:%M:%S"),
                entry_price=round(float(entry_price), 2),
                tgt_level=round(float(tgt), 2),
                sl_level=round(float(sl), 2),
                exit_time=idx[i].strftime("%H:%M:%S"),
                exit_price=round(float(exit_price), 2),
                exit_reason=reason,
                qty=int(qty),
                charges=round(float(charges), 2),
                pnl=pnl,
                trade_runtime_mins=round(runtime_secs / 60.0, 2),
                trade_runtime_secs=runtime_secs,
                side=side,
            )
        )
        in_pos = False
        last_exit_sod = sod[i]
        trades_today += 1

    # safety: force-close any still-open position at the last bar of the day
    if in_pos:
        i = n - 1
        exit_price = c[i]
        if side == "long":
            charges = equity_intraday_charges(qty, entry_price, exit_price)
            gross = (exit_price - entry_price) * qty
        else:
            charges = equity_intraday_charges(qty, exit_price, entry_price)
            gross = (entry_price - exit_price) * qty
        pnl = round(gross - charges, 2)
        equity += pnl
        runtime_secs = int(sod[i] - sod[entry_i])
        trades.append(
            Trade(
                date=date_str,
                entry_time=idx[entry_i].strftime("%H:%M:%S"),
                entry_price=round(float(entry_price), 2),
                tgt_level=round(float(tgt), 2),
                sl_level=round(float(sl), 2),
                exit_time=idx[i].strftime("%H:%M:%S"),
                exit_price=round(float(exit_price), 2),
                exit_reason="FORCE_EXIT",
                qty=int(qty),
                charges=round(float(charges), 2),
                pnl=pnl,
                trade_runtime_mins=round(runtime_secs / 60.0, 2),
                trade_runtime_secs=runtime_secs,
                side=side,
            )
        )

    return trades, equity
