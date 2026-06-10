"""Configuration for the intraday 1-second backtest simulator.

Mirrors the strategy spec (config.py section). Times are IST (Asia/Kolkata).
"""
from dataclasses import dataclass


@dataclass
class TradingConfig:
    # ---- session timing (IST) ----
    trading_start: str = "09:15:00"     # market open
    trading_end: str = "15:00:00"       # force-exit time (hard EOD close)
    session_close: str = "15:30:00"     # last valid data time (filter bound)
    no_entry_before: str = "09:35:00"   # no entries in first ~20 min

    # ---- lookback / feature requirements ----
    lookback_minutes: int = 60          # window resampled to 1-min for features
    min_lookback_minutes: int = 20      # skip entry if less data is available

    # ---- risk / sizing ----
    min_rr_ratio: float = 1.5           # required predicted reward:risk to enter
    risk_per_trade: float = 0.01        # 1% of equity at risk (risk-based sizing)
    use_risk_sizing: bool = False       # False -> fixed qty; True -> 1% risk sizing
    default_qty: int = 100              # fixed quantity if not risk-sizing
    initial_equity: float = 100_000.0   # starting capital (for sizing + reporting)
    slippage: float = 0.0005            # fractional buffer (optional; 0 to disable)

    # ---- ATR-barrier (triple-barrier) parameters ----
    atr_period: int = 14
    atr_multiplier_tp: float = 2.0      # TP distance = ATR * this
    atr_multiplier_sl: float = 1.0      # SL distance = ATR * this
    max_hold_minutes: int | None = None  # None = hold until TP/SL/EOD

    # ---- entry filters (optional toggles) ----
    use_ema_filter: bool = True         # long needs price>EMA20, short price<EMA20
    use_candle_filter: bool = True      # long needs bullish bar, short bearish
    use_adx_filter: bool = False        # require ADX > adx_threshold
    adx_threshold: float = 20.0
    use_volume_filter: bool = False     # require volume spike vs 20-period avg
    volume_spike_ratio: float = 1.2

    allow_long: bool = True
    allow_short: bool = True

    ema_period: int = 20
    adx_period: int = 14
    volume_avg_period: int = 20

    # ---- optimization levers (added to improve results) ----
    entry_on_close: bool = True         # enter at bar close (realistic) vs high/low (worst fill)
    cooldown_seconds: int = 0           # min gap after an exit before the next entry
    max_trades_per_day: int | None = None  # cap trades/day to curb overtrading + charges
    use_trend_filter: bool = False      # require EMA(fast) vs EMA(slow) alignment with side
    ema_fast: int = 9
    ema_slow: int = 21
    min_atr_pct: float = 0.0            # skip if ATR/price below this (dead/low-vol market)
    min_pred_mult: float = 0.0          # (ML) min predicted favorable excursion in ATR units to trade
