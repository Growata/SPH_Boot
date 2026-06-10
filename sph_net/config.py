"""Central configuration for SPH-Net.

Hyperparameters follow the paper (Sec. IV-B) where applicable. The data is
intraday with 5 features (no Adj Close), so FEATURES is adapted accordingly.
"""
from dataclasses import dataclass, field
from typing import List


# The paper uses 6 features (incl. Adj Close). The provided intraday CSVs only
# have OHLCV, so we use 5. Adj Close has no meaning for intraday data.
FEATURES: List[str] = ["open", "high", "low", "close", "volume"]
TARGET_COL: str = "close"          # we predict the next-step close price
DATETIME_COL: str = "datetime"


@dataclass
class Config:
    # ---- data ----
    features: List[str] = field(default_factory=lambda: list(FEATURES))
    target_col: str = TARGET_COL
    window: int = 64               # length of input sequence (timesteps). Divisible by 2/4/8/16.
    horizon: int = 1              # predict 1 step ahead
    train_ratio: float = 0.70     # paper: 70/30 split

    # ---- model (paper Sec. IV-B) ----
    embed_dim: int = 128          # patch embedding dimension
    d_model: int = 128            # transformer hidden dim
    n_patches: int = 16           # ViT patch count. Paper best config: patches=16
    vit_layers: int = 2           # ViT encoder depth (Trend Recognition Feature Extractor)
    pred_layers: int = 4          # Transformer encoder depth (Deep Time-Series Predictor)
    n_heads: int = 8              # paper default 8; best ablation head=4
    ffn_dim: int = 256            # feedforward hidden dim
    dropout: float = 0.1

    # ---- training (paper Sec. IV-B / V) ----
    lr: float = 1e-3              # Adam learning rate
    batch_size: int = 32
    epochs: int = 100
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42

    # ---- runtime ----
    device: str = "cuda"          # falls back to cpu automatically if unavailable
    num_workers: int = 0          # 0 is safest on Windows
