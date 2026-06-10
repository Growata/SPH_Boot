# SPH_boot

Two related research/engineering projects on financial time-series modeling:

## 1. [`sph_net/`](sph_net/) — SPH-Net stock price prediction

A faithful PyTorch implementation of **SPH-Net** (arXiv:2509.15414v1), a hybrid
Vision-Transformer + Transformer model for stock price prediction. Includes the
full pipeline: data preprocessing, model, training, evaluation (MSE/R² +
directional metrics), and visualizations. See [sph_net/README.md](sph_net/README.md).

## 2. [`backtester/`](backtester/) — Intraday 1-second backtest + ML strategy

An event-driven, bar-by-bar intraday backtesting framework (long/short, ATR/ML
TP-SL barriers, full Indian intraday charges, force-exit), plus an ML pipeline
(triple-barrier labeling + XGBoost TP/SL models) and a train/validation
parameter optimizer. See [backtester/README.md](backtester/README.md), including
the honest **Findings** section on edge limitations of 1-minute OHLCV.

## Data

Input datasets (1-second / 1-minute OHLCV CSVs) and generated outputs/models are
intentionally **not committed** (see `.gitignore`) — they are large and/or
regenerable. Place CSVs in `datasets/` and run per each subproject's README.

## Setup

```bash
pip install -r sph_net/requirements.txt   # PyTorch model
pip install -r backtester/requirements.txt # backtester + ML (if present)
```
