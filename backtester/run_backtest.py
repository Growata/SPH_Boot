"""Backtest runner: replay 1-second data day-by-day and emit the two output
files with the exact required headers.

Usage
-----
  # backtest the SUZENE 2025 1-second file (ATR-barrier predictor)
  python run_backtest.py --sim-csv "../datasets/SUZENE_cash_2025-01-01_to_2026-05-15_1second_data_filled.csv"

  # quick test: first 3 trading days only
  python run_backtest.py --sim-csv "<path>" --max-days 3

Outputs (in --out-dir, default ./outputs):
  trades.csv   - one row per closed trade
  summary.csv  - one row per trading day
"""
import argparse
import json
import os
from dataclasses import asdict
from typing import List

import pandas as pd

from metrics import compute_performance
from predictors import ATRBarrierPredictor, MLModelPredictor
from simulator import Trade, simulate_day
from trading_config import TradingConfig

MODEL_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

TRADES_HEADERS = [
    "date", "entry_time", "entry_price", "tgt_level", "sl_level",
    "exit_time", "exit_price", "exit_reason", "qty", "charges", "pnl",
    "trade_runtime_mins", "trade_runtime_secs", "TRADING_START", "TRADING_END",
]

SUMMARY_HEADERS = [
    "date", "TRADING_START", "TRADING_END", "num_trades", "wins", "win_rate",
    "sl_rate", "max_consec_losses", "force_exits", "pos_force_exit%",
    "neg_force_exit%", "total_net_pnl", "avg_pnl",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Intraday 1-second backtest simulator")
    p.add_argument("--sim-csv", required=True, help="Path to the 1-second data CSV.")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    p.add_argument("--max-days", type=int, default=None, help="Limit to first N trading days.")
    p.add_argument("--start-date", default=None, help="Only simulate dates >= this (YYYY-MM-DD).")
    p.add_argument("--end-date", default=None, help="Only simulate dates <= this (YYYY-MM-DD).")
    p.add_argument("--qty", type=int, default=None, help="Fixed quantity per trade.")
    p.add_argument("--risk-sizing", action="store_true", help="Use 1%% risk-based sizing.")
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--short-only", action="store_true")
    p.add_argument("--adx-filter", action="store_true")
    p.add_argument("--volume-filter", action="store_true")
    p.add_argument("--use-best", action="store_true",
                   help="Load optimized params from best_config.json (overrides defaults).")
    p.add_argument("--best-config", default=None,
                   help="Path to a best_config.json (defaults to <out-dir>/best_config.json).")
    p.add_argument("--use-model", action="store_true",
                   help="Use the trained ML TP/SL models instead of the ATR baseline.")
    p.add_argument("--model-dir", default=MODEL_DIR_DEFAULT)
    p.add_argument("--oos-only", action="store_true",
                   help="With --use-model, simulate only dates after the model's train_end.")
    p.add_argument("--min-mult", type=float, default=0.25,
                   help="Floor on predicted ATR-excursion multiples (ML predictor).")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> TradingConfig:
    cfg = TradingConfig()

    # apply optimized params first, so explicit CLI flags can still override them
    if args.use_best or args.best_config:
        path = args.best_config or os.path.join(args.out_dir, "best_config.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"best_config.json not found at {path}. Run optimize.py first."
            )
        with open(path) as f:
            payload = json.load(f)
        overrides = payload.get("overrides", payload)
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        print(f"Loaded optimized config from {os.path.basename(path)}")

    if args.qty is not None:
        cfg.default_qty = args.qty
    if args.risk_sizing:
        cfg.use_risk_sizing = True
    if args.long_only:
        cfg.allow_short = False
    if args.short_only:
        cfg.allow_long = False
    if args.adx_filter:
        cfg.use_adx_filter = True
    if args.volume_filter:
        cfg.use_volume_filter = True
    return cfg


def load_sim_data(path: str, cfg: TradingConfig) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "datetime" not in df.columns:
        raise ValueError(f"Expected a 'datetime' column, found {list(df.columns)}")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    # restrict to the trading session
    df = df.between_time(cfg.trading_start, cfg.session_close)
    return df[["open", "high", "low", "close", "volume"]]


def _max_consec_losses(pnls: List[float]) -> int:
    best = cur = 0
    for p in pnls:
        if p < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def daily_summary(day_trades: List[Trade], date_str: str, cfg: TradingConfig) -> dict:
    n = len(day_trades)
    pnls = [t.pnl for t in day_trades]
    wins = sum(1 for p in pnls if p > 0)
    sls = sum(1 for t in day_trades if t.exit_reason == "SL")
    forced = [t for t in day_trades if t.exit_reason == "FORCE_EXIT"]
    fe = len(forced)
    pos_fe = sum(1 for t in forced if t.pnl > 0)
    neg_fe = sum(1 for t in forced if t.pnl < 0)
    total = round(sum(pnls), 2)

    return {
        "date": date_str,
        "TRADING_START": cfg.trading_start,
        "TRADING_END": cfg.trading_end,
        "num_trades": n,
        "wins": wins,
        "win_rate": round(wins / n, 4) if n else 0.0,
        "sl_rate": round(sls / n, 4) if n else 0.0,
        "max_consec_losses": _max_consec_losses(pnls),
        "force_exits": fe,
        "pos_force_exit%": round(100 * pos_fe / fe, 2) if fe else 0.0,
        "neg_force_exit%": round(100 * neg_fe / fe, 2) if fe else 0.0,
        "total_net_pnl": total,
        "avg_pnl": round(total / n, 2) if n else 0.0,
    }


def trade_to_row(t: Trade, cfg: TradingConfig) -> dict:
    d = asdict(t)
    d.pop("side", None)
    d["TRADING_START"] = cfg.trading_start
    d["TRADING_END"] = cfg.trading_end
    return d


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading 1-second data: {os.path.basename(args.sim_csv)}")
    df = load_sim_data(args.sim_csv, cfg)
    print(f"  rows: {len(df):,}  range: {df.index.min()} -> {df.index.max()}")

    # ---- choose predictor ----
    train_end = None
    if args.use_model:
        predictor = MLModelPredictor.from_dir(args.model_dir, min_mult=args.min_mult)
        print(f"Using trained ML models from {args.model_dir}")
        meta_path = os.path.join(args.model_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                train_end = pd.Timestamp(json.load(f).get("train_end"))
    else:
        predictor = ATRBarrierPredictor(cfg)

    # group by calendar date
    dates = sorted(set(df.index.normalize()))
    if args.use_model and args.oos_only and train_end is not None:
        cutoff = train_end.normalize()
        before = len(dates)
        dates = [d for d in dates if d > cutoff]
        print(f"  out-of-sample only: keeping {len(dates)}/{before} days after {cutoff.date()}")
    if args.start_date:
        dates = [d for d in dates if d >= pd.Timestamp(args.start_date)]
    if args.end_date:
        dates = [d for d in dates if d <= pd.Timestamp(args.end_date)]
    if args.max_days:
        dates = dates[: args.max_days]
    print(f"  simulating {len(dates)} trading day(s)")
    all_trades: List[Trade] = []
    summaries: List[dict] = []
    equity = cfg.initial_equity

    for d in dates:
        day_df = df.loc[d : d + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
        if day_df.empty:
            continue
        day_trades, equity = simulate_day(day_df, cfg, predictor, equity)
        all_trades.extend(day_trades)
        summaries.append(daily_summary(day_trades, d.strftime("%Y-%m-%d"), cfg))

    # ---- write outputs ----
    trades_df = pd.DataFrame([trade_to_row(t, cfg) for t in all_trades], columns=TRADES_HEADERS)
    summary_df = pd.DataFrame(summaries, columns=SUMMARY_HEADERS)

    trades_path = os.path.join(args.out_dir, "trades.csv")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    trades_df.to_csv(trades_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    # ---- console report ----
    n = len(all_trades)
    print("\n===== BACKTEST RESULT =====")
    if not n:
        print("  no trades taken")
    else:
        perf = compute_performance([t.pnl for t in all_trades], cfg.initial_equity)
        tps = sum(1 for t in all_trades if t.exit_reason == "TP")
        sls = sum(1 for t in all_trades if t.exit_reason == "SL")
        fes = sum(1 for t in all_trades if t.exit_reason == "FORCE_EXIT")
        print(f"  trades: {perf.num_trades}  | wins: {perf.wins}  | win rate: {perf.win_rate*100:.2f}%")
        print(f"  exits -> TP: {tps}  SL: {sls}  FORCE: {fes}")
        print(f"  total net PnL: {perf.total_net_pnl:,.2f}   (return {perf.return_pct:.2f}%)")
        print(f"  profit factor: {perf.profit_factor}   expectancy/trade: {perf.expectancy:,.2f}")
        print(f"  avg win: {perf.avg_win:,.2f}   avg loss: {perf.avg_loss:,.2f}")
        print(f"  max drawdown: {perf.max_drawdown:,.2f}   Sharpe(per-trade): {perf.sharpe}")
        print(f"  final equity:  {perf.final_equity:,.2f}  (start {cfg.initial_equity:,.0f})")
    print(f"\n  trades  -> {trades_path}")
    print(f"  summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
