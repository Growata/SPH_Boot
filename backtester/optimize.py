"""Parameter optimizer for the backtest strategy.

Searches the strategy parameters to maximize results, the honest way:

  * Load the data once, split trading days into TRAIN (first 70%) and
    VALIDATION (last 30%) chronologically.
  * Random-search the parameter grid; score each config on TRAIN net PnL
    (with a minimum-trades floor so a couple of lucky trades can't win).
  * Re-rank the top configs by VALIDATION performance — the config that
    generalizes, not the one that curve-fit the training days, wins.
  * Save the winner to best_config.json and print a leaderboard.

This avoids the classic optimization trap of maximizing in-sample PnL and
calling it a strategy.

Usage
-----
  python optimize.py --sim-csv "<csv>" --max-days 40 --trials 40
  python optimize.py --sim-csv "<csv>" --max-days 40 --trials 60 --objective pnl
"""
import argparse
import json
import os
import random
from dataclasses import asdict, replace
from typing import List

import pandas as pd

from metrics import compute_performance, objective_score
from predictors import ATRBarrierPredictor, MLModelPredictor
from simulator import run_over_days
from trading_config import TradingConfig

# ---- the search spaces ------------------------------------------------------
# Execution params common to both predictor types.
SEARCH_SPACE_COMMON = {
    "cooldown_seconds": [0, 60, 180, 300, 600],
    "max_trades_per_day": [None, 3, 5, 8, 12],
    "use_trend_filter": [False, True],
    "use_adx_filter": [False, True],
    "min_atr_pct": [0.0, 0.0005, 0.001, 0.002],
    "entry_on_close": [True],          # better fills; kept fixed
    "min_rr_ratio": [1.2, 1.5, 2.0, 2.5],
}
# ATR-baseline-only knobs (the ML predictor ignores ATR multipliers).
SEARCH_SPACE_ATR = {
    "atr_multiplier_tp": [1.5, 2.0, 2.5, 3.0, 4.0],
    "atr_multiplier_sl": [1.0, 1.5, 2.0, 2.5],
}
# ML-only knob: minimum predicted favorable excursion (ATR units) to bother trading.
SEARCH_SPACE_MODEL = {
    "min_pred_mult": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimize the backtest strategy parameters")
    p.add_argument("--sim-csv", required=True)
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    p.add_argument("--max-days", type=int, default=40, help="Total days used (train+val).")
    p.add_argument("--trials", type=int, default=40, help="Number of random configs to try.")
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--min-trades", type=int, default=15, help="Min train trades to qualify.")
    p.add_argument("--top-k", type=int, default=8, help="Configs re-ranked on validation.")
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--short-only", action="store_true")
    p.add_argument("--use-model", action="store_true",
                   help="Optimize execution on top of the trained ML models (OOS days only).")
    p.add_argument("--model-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    p.add_argument("--min-mult", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_data(path: str, cfg: TradingConfig) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    df = df.between_time(cfg.trading_start, cfg.session_close)
    return df[["open", "high", "low", "close", "volume"]]


def sample_config(base: TradingConfig, rng: random.Random, space: dict) -> TradingConfig:
    overrides = {k: rng.choice(v) for k, v in space.items()}
    return replace(base, **overrides)


def evaluate(df, days, cfg: TradingConfig, ml_predictor=None):
    predictor = ml_predictor if ml_predictor is not None else ATRBarrierPredictor(cfg)
    trades, _ = run_over_days(df, days, cfg, predictor, cfg.initial_equity)
    perf = compute_performance([t.pnl for t in trades], cfg.initial_equity)
    return perf


def config_overrides(cfg: TradingConfig, space: dict) -> dict:
    return {k: getattr(cfg, k) for k in space}


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    base = TradingConfig()
    if args.long_only:
        base.allow_short = False
    if args.short_only:
        base.allow_long = False
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- predictor + search space ----
    ml_predictor = None
    train_end = None
    if args.use_model:
        ml_predictor = MLModelPredictor.from_dir(args.model_dir, min_mult=args.min_mult)
        space = {**SEARCH_SPACE_COMMON, **SEARCH_SPACE_MODEL}
        meta_path = os.path.join(args.model_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                train_end = pd.Timestamp(json.load(f).get("train_end"))
        print(f"Optimizing EXECUTION on top of ML models ({args.model_dir})")
    else:
        space = {**SEARCH_SPACE_COMMON, **SEARCH_SPACE_ATR}

    print(f"Loading: {os.path.basename(args.sim_csv)}")
    df = load_data(args.sim_csv, base)
    dates = sorted(set(df.index.normalize()))
    if args.use_model and train_end is not None:
        cutoff = train_end.normalize()
        before = len(dates)
        dates = [d for d in dates if d > cutoff]
        print(f"  OOS only: {len(dates)}/{before} days after {cutoff.date()} (model never saw these)")
    dates = dates[: args.max_days]
    split = int(len(dates) * args.train_frac)
    train_days, val_days = dates[:split], dates[split:]
    print(f"  days: {len(dates)}  -> exec-train {len(train_days)} | exec-val {len(val_days)}")

    # ---- baseline (default execution params) for comparison ----
    baseline_cfg = replace(base)
    base_train = evaluate(df, train_days, baseline_cfg, ml_predictor)
    base_val = evaluate(df, val_days, baseline_cfg, ml_predictor)
    print("\nBASELINE (default execution params):")
    print(f"  train: {base_train.summary_line()}")
    print(f"  valid: {base_val.summary_line()}")

    # ---- random search on TRAIN ----
    print(f"\nSearching {args.trials} configs on exec-train days...")
    results = []
    seen = set()
    for tno in range(args.trials):
        cfg = sample_config(base, rng, space)
        key = json.dumps(config_overrides(cfg, space), sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        perf = evaluate(df, train_days, cfg, ml_predictor)
        score = objective_score(perf, min_trades=args.min_trades)
        results.append((score, cfg, perf))

    qualified = [r for r in results if r[0] != float("-inf")]
    qualified.sort(key=lambda r: r[0], reverse=True)
    if not qualified:
        print("No config met the minimum-trades floor. Lower --min-trades or add days.")
        return 1

    # ---- re-rank top-K on VALIDATION ----
    print(f"\nTop {min(args.top_k, len(qualified))} train configs, validated:")
    print(f"{'#':>2}  {'train':>52}   |  validation")
    reranked = []
    for rank, (score, cfg, perf) in enumerate(qualified[: args.top_k], 1):
        vperf = evaluate(df, val_days, cfg, ml_predictor)
        reranked.append((vperf.total_net_pnl, cfg, perf, vperf))
        print(f"{rank:>2}  {perf.summary_line()}")
        print(f"     -> valid: {vperf.summary_line()}")

    reranked.sort(key=lambda r: r[0], reverse=True)
    best_val_pnl, best_cfg, best_train, best_val = reranked[0]

    # ---- save winner ----
    best_overrides = config_overrides(best_cfg, space)
    best_path = os.path.join(args.out_dir, "best_config.json")
    with open(best_path, "w") as f:
        json.dump(
            {
                "overrides": best_overrides,
                "train": asdict(best_train),
                "validation": asdict(best_val),
            },
            f,
            indent=2,
            default=str,
        )

    print("\n===== BEST CONFIG (by validation net PnL) =====")
    for k, v in best_overrides.items():
        print(f"  {k}: {v}")
    print(f"\n  train     : {best_train.summary_line()}")
    print(f"  validation: {best_val.summary_line()}")
    print(f"\n  baseline valid net : {base_val.total_net_pnl:,.2f}")
    print(f"  optimized valid net: {best_val.total_net_pnl:,.2f}")
    improvement = best_val.total_net_pnl - base_val.total_net_pnl
    print(f"  improvement        : {improvement:,.2f}")
    print(f"\nSaved -> {best_path}")
    print("Run the full backtest with it:  python run_backtest.py --sim-csv \"<csv>\" --use-best")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
