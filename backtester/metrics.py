"""Aggregate performance metrics + an optimization objective.

Turns a list of closed trades into the numbers that actually tell you whether
the strategy is any good: net PnL, profit factor, expectancy, win rate, max
drawdown, and a per-trade Sharpe proxy.
"""
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Performance:
    num_trades: int
    wins: int
    losses: int
    win_rate: float
    total_net_pnl: float
    gross_profit: float
    gross_loss: float
    profit_factor: float       # gross_profit / gross_loss
    avg_win: float
    avg_loss: float
    expectancy: float          # mean pnl per trade
    max_drawdown: float        # currency, on the equity curve
    return_pct: float          # total pnl / initial equity
    sharpe: float              # per-trade mean/std (annualized-ish proxy)
    final_equity: float

    def summary_line(self) -> str:
        return (
            f"trades={self.num_trades:4d}  net={self.total_net_pnl:12,.2f}  "
            f"PF={self.profit_factor:5.2f}  win%={self.win_rate*100:5.1f}  "
            f"exp={self.expectancy:8.2f}  maxDD={self.max_drawdown:11,.2f}  "
            f"ret%={self.return_pct:6.2f}"
        )


def compute_performance(pnls: List[float], initial_equity: float) -> Performance:
    n = len(pnls)
    arr = np.asarray(pnls, dtype=np.float64) if n else np.array([0.0])

    wins_mask = arr > 0
    loss_mask = arr < 0
    wins = int(wins_mask.sum())
    losses = int(loss_mask.sum())

    gross_profit = float(arr[wins_mask].sum()) if wins else 0.0
    gross_loss = float(-arr[loss_mask].sum()) if losses else 0.0
    total = float(arr.sum()) if n else 0.0

    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (
        float("inf") if gross_profit > 0 else 0.0
    )
    avg_win = gross_profit / wins if wins else 0.0
    avg_loss = -gross_loss / losses if losses else 0.0
    expectancy = total / n if n else 0.0

    # equity curve & max drawdown
    equity = initial_equity + np.cumsum(arr) if n else np.array([initial_equity])
    running_peak = np.maximum.accumulate(equity)
    drawdown = equity - running_peak
    max_dd = float(drawdown.min()) if n else 0.0

    std = arr.std(ddof=1) if n > 1 else 0.0
    sharpe = float(arr.mean() / std * np.sqrt(n)) if std > 0 else 0.0

    return Performance(
        num_trades=n,
        wins=wins,
        losses=losses,
        win_rate=wins / n if n else 0.0,
        total_net_pnl=round(total, 2),
        gross_profit=round(gross_profit, 2),
        gross_loss=round(gross_loss, 2),
        profit_factor=round(profit_factor, 3) if np.isfinite(profit_factor) else profit_factor,
        avg_win=round(avg_win, 2),
        avg_loss=round(avg_loss, 2),
        expectancy=round(expectancy, 2),
        max_drawdown=round(max_dd, 2),
        return_pct=round(total / initial_equity * 100, 2) if initial_equity else 0.0,
        sharpe=round(sharpe, 3),
        final_equity=round(initial_equity + total, 2),
    )


def objective_score(perf: Performance, min_trades: int = 15) -> float:
    """Score a config for the optimizer.

    Maximizes net PnL but disqualifies configs that barely traded (a couple of
    lucky trades is not a strategy). Returns -inf when below the trade floor.
    """
    if perf.num_trades < min_trades:
        return float("-inf")
    return perf.total_net_pnl
