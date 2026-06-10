"""Backtesting for SPH-Net predictions.

Strategy: LONG / SHORT (always in the market).
  At each test step we know the current close (prev_close) and the model's
  prediction of the next close (y_pred). We take:
      position = +1 (long)  if y_pred > prev_close
      position = -1 (short) otherwise
  The position earns the realized next-step return, minus transaction costs
  charged on position changes (turnover).

This is a vectorized, single-instrument, full-capital backtest intended to
measure the economic value of the model's directional signal — not a
production trading system. No slippage, market impact, or borrow fees beyond
the flat per-side cost are modeled.
"""
from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class BacktestResult:
    total_return: float          # strategy net cumulative return (fraction)
    buy_hold_return: float       # passive long return over same period
    sharpe: float                # annualized Sharpe of net returns
    max_drawdown: float          # most negative peak-to-trough (fraction, <= 0)
    win_rate: float              # fraction of steps with positive net return
    num_trades: int              # number of position changes (incl. initial entry)
    n_steps: int
    cost_bps: float
    equity_curve: np.ndarray = field(repr=False, default=None)
    buy_hold_curve: np.ndarray = field(repr=False, default=None)

    def as_dict(self) -> Dict[str, float]:
        return {
            "TotalReturn%": round(self.total_return * 100, 3),
            "BuyHold%": round(self.buy_hold_return * 100, 3),
            "Sharpe": round(self.sharpe, 3),
            "MaxDD%": round(self.max_drawdown * 100, 3),
            "WinRate%": round(self.win_rate * 100, 2),
            "Trades": self.num_trades,
        }


def _max_drawdown(equity: np.ndarray) -> float:
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity / running_peak - 1.0
    return float(drawdown.min()) if len(drawdown) else 0.0


def backtest_long_short(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    prev_close: np.ndarray,
    cost_bps: float = 5.0,
    periods_per_year: int = 93_750,
) -> BacktestResult:
    """Run the long/short backtest.

    Parameters
    ----------
    y_pred : predicted next-step close (price units)
    y_true : actual next-step close (price units)
    prev_close : current close at decision time (price units)
    cost_bps : transaction cost per side, in basis points (5 bps = 0.05%).
               A position flip (long<->short) crosses the spread twice and is
               charged 2x this rate.
    periods_per_year : for annualizing Sharpe. Default ~93,750 = 375 NSE
               trading minutes/day * ~250 days/year (1-minute bars).
    """
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    prev_close = np.asarray(prev_close, dtype=np.float64)

    n = len(y_true)
    if n == 0:
        raise ValueError("Empty series passed to backtest.")

    # Realized next-step return of the underlying.
    market_ret = (y_true - prev_close) / prev_close

    # Directional position from the model's signal.
    position = np.where(y_pred > prev_close, 1.0, -1.0)

    # Turnover-based transaction cost. prev position starts flat (0).
    prev_position = np.concatenate([[0.0], position[:-1]])
    turnover = np.abs(position - prev_position)        # 1 on entry, 2 on a flip
    cost_rate = cost_bps / 1e4
    costs = turnover * cost_rate

    gross_ret = position * market_ret
    net_ret = gross_ret - costs

    equity = np.cumprod(1.0 + net_ret)
    buy_hold = np.cumprod(1.0 + market_ret)

    total_return = float(equity[-1] - 1.0)
    buy_hold_return = float(buy_hold[-1] - 1.0)

    std = net_ret.std(ddof=1) if n > 1 else 0.0
    sharpe = float(net_ret.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0

    win_rate = float(np.mean(net_ret > 0))
    num_trades = int(np.sum(turnover > 0))
    max_dd = _max_drawdown(equity)

    return BacktestResult(
        total_return=total_return,
        buy_hold_return=buy_hold_return,
        sharpe=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        num_trades=num_trades,
        n_steps=n,
        cost_bps=cost_bps,
        equity_curve=equity,
        buy_hold_curve=buy_hold,
    )


def plot_equity(result: BacktestResult, name: str, out_dir: str) -> str:
    """Plot the strategy equity curve vs buy-and-hold."""
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(result.equity_curve, label=f"SPH-Net L/S ({result.cost_bps:.0f}bps)", linewidth=1.2)
    ax.plot(result.buy_hold_curve, label="Buy & Hold", linewidth=1.0, alpha=0.8)
    ax.axhline(1.0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_title(
        f"Backtest Equity - {name}  |  "
        f"Ret {result.total_return*100:.1f}%  Sharpe {result.sharpe:.2f}  "
        f"MaxDD {result.max_drawdown*100:.1f}%"
    )
    ax.set_xlabel("Test step")
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_equity.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
