"""TP / SL level predictors for the backtest.

The simulator is model-agnostic: it asks a predictor for the target and
stop-loss price levels given the entry price, the current ATR, and the side.

`ATRBarrierPredictor` implements the triple-barrier definition from the spec
(TP/SL = entry +/- ATR * multiplier). This lets the backtest run end-to-end
today, before the XGBoost/LightGBM TP/SL models are trained.

`MLModelPredictor` is a slot for the trained models (tp_model.pkl / sl_model.pkl);
plug it in once those exist, keeping the simulator unchanged.
"""
import os
from dataclasses import dataclass
from typing import Protocol, Tuple

from trading_config import TradingConfig


class TPSLPredictor(Protocol):
    def predict(
        self, entry_price: float, atr: float, side: str, feat_row=None
    ) -> Tuple[float, float]:
        """Return (target_price, stop_loss_price) for the given side ('long'/'short').

        feat_row is the ordered model-feature vector for the current bar; ignored
        by predictors that don't need it (e.g. the ATR baseline).
        """
        ...


@dataclass
class ATRBarrierPredictor:
    """Triple-barrier ATR levels (spec Phase 3)."""

    cfg: TradingConfig

    def predict(self, entry_price: float, atr: float, side: str, feat_row=None) -> Tuple[float, float]:
        tp_dist = self.cfg.atr_multiplier_tp * atr
        sl_dist = self.cfg.atr_multiplier_sl * atr
        if side == "long":
            return entry_price + tp_dist, entry_price - sl_dist
        # short: target is below, stop is above
        return entry_price - tp_dist, entry_price + sl_dist


class MLModelPredictor:
    """Wraps the trained forward-excursion regressors.

    up_model predicts up_mult, down_model predicts down_mult (both in ATR units).
    Levels are reconstructed around the entry price:

        long : TP = entry + up*ATR,   SL = entry - down*ATR
        short: TP = entry - down*ATR, SL = entry + up*ATR

    A minimum excursion floor keeps predicted distances sane (never zero), so RR
    and the TP>high / SL<low gates in the simulator stay meaningful.
    """

    def __init__(self, up_model, down_model, feature_columns, min_mult: float = 0.25):
        self.up_model = up_model
        self.down_model = down_model
        self.feature_columns = feature_columns
        self.min_mult = min_mult

    def predict(self, entry_price: float, atr: float, side: str, feat_row=None) -> Tuple[float, float]:
        import numpy as np

        if feat_row is None:
            raise RuntimeError("MLModelPredictor needs feat_row (the model feature vector).")
        x = np.asarray(feat_row, dtype=float).reshape(1, -1)
        up = max(float(self.up_model.predict(x)[0]), self.min_mult)
        down = max(float(self.down_model.predict(x)[0]), self.min_mult)

        if side == "long":
            return entry_price + up * atr, entry_price - down * atr
        # short: profit on a down move, stop on an up move
        return entry_price - down * atr, entry_price + up * atr

    @classmethod
    def from_dir(cls, model_dir: str, min_mult: float = 0.25) -> "MLModelPredictor":
        import joblib

        up = joblib.load(os.path.join(model_dir, "tp_model.pkl"))
        down = joblib.load(os.path.join(model_dir, "sl_model.pkl"))
        feats = joblib.load(os.path.join(model_dir, "feature_columns.pkl"))
        return cls(up, down, feats, min_mult=min_mult)
