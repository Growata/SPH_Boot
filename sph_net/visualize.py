"""Visualizations reproducing the paper's figures (Sec. V-C).

  Fig. 3  -> correlation heatmap of the numerical features
  Fig. 4  -> predicted vs actual closing prices
  Fig. 5  -> SMA / EMA moving averages vs actual prices
"""
import os

import matplotlib

matplotlib.use("Agg")  # headless backend (no display needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns

    _HAS_SNS = True
except Exception:  # seaborn optional
    _HAS_SNS = False

from config import Config


def correlation_heatmap(df: pd.DataFrame, cfg: Config, name: str, out_dir: str) -> str:
    """Fig. 3: correlation heatmap of the six (here five) numerical features."""
    corr = df[cfg.features].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    if _HAS_SNS:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, ax=ax)
    else:
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cfg.features)))
        ax.set_yticks(range(len(cfg.features)))
        ax.set_xticklabels(cfg.features, rotation=45, ha="right")
        ax.set_yticklabels(cfg.features)
        for i in range(len(cfg.features)):
            for j in range(len(cfg.features)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax)
    ax.set_title(f"Correlation Heatmap - {name}")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_heatmap.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def pred_vs_actual(
    y_true: np.ndarray, y_pred: np.ndarray, name: str, out_dir: str, max_points: int = 1500
) -> str:
    """Fig. 4: predicted vs actual closing prices on the test set."""
    n = len(y_true)
    sl = slice(0, min(n, max_points))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y_true[sl], label="Actual", linewidth=1.2)
    ax.plot(y_pred[sl], label="Predicted", linewidth=1.0, alpha=0.8)
    ax.set_title(f"Predicted vs Actual Close - {name}")
    ax.set_xlabel("Test step")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_pred_vs_actual.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def moving_averages(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    name: str,
    out_dir: str,
    sma_window: int = 20,
    ema_span: int = 20,
    max_points: int = 1500,
) -> str:
    """Fig. 5: SMA & EMA vs actual prices, with SPH-Net prediction overlaid."""
    n = len(y_true)
    sl = slice(0, min(n, max_points))
    s = pd.Series(y_true[sl])
    sma = s.rolling(sma_window, min_periods=1).mean()
    ema = s.ewm(span=ema_span, adjust=False).mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s.values, label="Actual", linewidth=1.2)
    ax.plot(sma.values, label=f"SMA({sma_window})", linewidth=1.0)
    ax.plot(ema.values, label=f"EMA({ema_span})", linewidth=1.0)
    ax.plot(y_pred[sl], label="SPH-Net", linewidth=1.0, alpha=0.8)
    ax.set_title(f"Moving Averages vs Actual - {name}")
    ax.set_xlabel("Test step")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, f"{name}_moving_avg.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
