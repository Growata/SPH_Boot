# Intraday 1-Second Backtest Simulator

Event-driven, bar-by-bar backtester implementing the **backtesting strategy**
extracted from the AlgoTrading spec (Phase 6 simulation engine). Long + short,
one trade at a time, ATR/model TP-SL barriers, full Indian intraday charges,
and mandatory force-exit at `15:00`.

> This is the **backtesting/simulation** layer only. The feature-engineering,
> triple-barrier *labeling*, and ML *model-training* phases of the spec are not
> included here — the simulator is model-agnostic and takes TP/SL levels from a
> pluggable predictor.

## How the strategy works

```
For each trading day, replay 1-second bars in order:

  WHILE FLAT, at each second (after 09:35, >=20min lookback):
    look up the latest COMPLETED 1-min feature bar (no look-ahead)
    LONG  if bullish bar & price>EMA20 & pred_tp>high & pred_sl<low & RR>=1.5
          -> entry = current 1-sec HIGH
    SHORT if bearish bar & price<EMA20 & pred_tp<low  & pred_sl>high & RR>=1.5
          -> entry = current 1-sec LOW
    size = fixed qty (default 100) or 1% risk-based

  WHILE IN A TRADE, at each second:
    LONG : SL if low<=sl_level (checked first) ; TP if high>=tgt_level
    SHORT: SL if high>=sl_level (checked first); TP if low<=tgt_level
    FORCE_EXIT at 15:00:00 (exit at close)

  net PnL = gross - equity_intraday_charges(...)
```

## TP/SL predictor (pluggable)

The simulator asks a predictor for `(target_price, stop_loss_price)`:

- **`ATRBarrierPredictor`** (default) — the spec's triple-barrier levels:
  `TP = entry ± ATR×2.0`, `SL = entry ∓ ATR×1.0`. Runs today, no trained model.
- **`MLModelPredictor`** — slot for the trained `tp_model.pkl` / `sl_model.pkl`
  regressors. Drop them in and pass to the simulator unchanged.

## Files

| File | Role |
|------|------|
| `trading_config.py` | All strategy parameters (times, lookback, RR, risk, ATR mults, filters, optimization levers) |
| `charges.py`        | `equity_intraday_charges()` — exact spec formula |
| `features.py`       | Resample 1s→1min + `add_features` (20 model features) + `MODEL_FEATURES` |
| `labeling.py`       | Triple-barrier forward-excursion targets (`up_mult`/`down_mult`, ATR units) |
| `train_model.py`    | Trains XGBoost TP/SL regressors; saves `models/*.pkl` + `metadata.json` |
| `predictors.py`     | TP/SL predictor interface + ATR-barrier baseline + `MLModelPredictor` |
| `simulator.py`      | The 1-second bar-by-bar engine (entry/exit/force-exit/sizing) |
| `metrics.py`        | Aggregate performance (profit factor, expectancy, Sharpe, drawdown) |
| `optimize.py`       | Train/validation param search (ATR or `--use-model`), saves `best_config.json` |
| `run_backtest.py`   | CLI runner; writes `trades.csv` + `summary.csv` |

## Full ML + optimization workflow

```powershell
# 1. train the TP/SL forward-excursion models on 1-minute data
python train_model.py --train-csv "<1m csv>" --horizon 30

# 2. backtest the model OUT-OF-SAMPLE (dates after the training window)
python run_backtest.py --sim-csv "<csv>" --use-model --oos-only

# 3. optimize execution params on top of the model (OOS days only, train/val split)
python optimize.py --sim-csv "<csv>" --use-model --max-days 60 --trials 40 --min-trades 8

# 4. run the winning config
python run_backtest.py --sim-csv "<csv>" --use-model --use-best
```

## ⚠️ Findings (read this)

This framework was run end-to-end on the provided BHAELE 1-minute data. The
honest result, measured out-of-sample at every stage:

| Stage | OOS return | Profit factor |
|-------|-----------|---------------|
| ATR baseline (defaults) | -188% | 0.12 (overtrading) |
| ATR + optimized params  | -3.3% | 0.70 |
| ML model (default exec) | -1.7% | 0.13 |
| ML model + optimized exec | **0.0% (stops trading)** | — |

The XGBoost models' MAE (1.82) barely beats predicting the constant mean
(1.85) — i.e. **1-minute OHLCV carries almost no signal** about 30-minute
forward moves on these single stocks, and Indian intraday charges (~₹45–390 per
round trip) erase any residual edge. The optimizer's "best" answer was to *not
trade* — the mathematically correct response to negative expectancy.

**This is a data/edge limitation, not an implementation bug.** The pipeline is
correct and reusable. Genuine edge would require richer inputs, e.g.:
- order-book / Level-2 depth, tick/trade flow (microstructure)
- cross-sectional / multi-stock features, sector or index context
- news / sentiment / events (the spec's "future scope")
- longer horizons or different instruments/markets
- alternative targets (e.g. classification of TP-before-SL with a confidence gate)

## Usage

```powershell
cd backtester

# full file (ATR-barrier predictor)
python run_backtest.py --sim-csv "../datasets/SUZENE_cash_2025-01-01_to_2026-05-15_1second_data_filled.csv"

# quick test: first 3 trading days
python run_backtest.py --sim-csv "<1s csv>" --max-days 3

# options
python run_backtest.py --sim-csv "<csv>" --qty 100 --long-only --adx-filter
python run_backtest.py --sim-csv "<csv>" --risk-sizing            # 1% risk sizing
python run_backtest.py --sim-csv "<csv>" --start-date 2025-06-01 --end-date 2025-06-30
```

Works on both 1-second and 1-minute CSVs (columns: `datetime,open,high,low,close,volume`).
On 1-minute data the exit checks are per-minute (coarser) but the logic is identical.

## Output files (exact required headers)

`trades.csv`
```
date,entry_time,entry_price,tgt_level,sl_level,exit_time,exit_price,exit_reason,
qty,charges,pnl,trade_runtime_mins,trade_runtime_secs,TRADING_START,TRADING_END
```
`summary.csv` (one row per day)
```
date,TRADING_START,TRADING_END,num_trades,wins,win_rate,sl_rate,max_consec_losses,
force_exits,pos_force_exit%,neg_force_exit%,total_net_pnl,avg_pnl
```

## Notes & assumptions

- Times treated as IST (data is already IST-naive).
- `SL checked before TP` on same-bar conflicts (conservative), per spec.
- `pos_force_exit%` / `neg_force_exit%` are computed as a percentage **of force
  exits** (positive vs negative). Adjust in `daily_summary()` if you want % of
  all trades.
- The default **ATR-barrier predictor is a baseline**, not a trained model — it
  enters on every momentum/EMA-qualified bar with a fixed 2:1 reward:risk. Win
  rate is expected to be modest until the real TP/SL regression models replace it.
- For the large 1-second files, use `--max-days` / date filters while iterating.
