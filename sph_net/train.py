"""Training and inference for SPH-Net (paper Sec. IV-B / V).

Adam optimizer, lr=1e-3, batch=32, 100 epochs, MSE loss.
"""
import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from data import PreparedData, make_loaders
from model import SPHNet, build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class InferenceResult:
    y_true_scaled: np.ndarray
    y_pred_scaled: np.ndarray
    prev_close_scaled: np.ndarray   # last close in each input window (scaled)
    y_true: np.ndarray              # original price units
    y_pred: np.ndarray
    prev_close: np.ndarray


def train_one(
    cfg: Config,
    prepared: PreparedData,
    verbose: bool = True,
) -> Tuple[SPHNet, torch.device]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    n_features = len(cfg.features)
    model = build_model(cfg, n_features).to(device)
    if verbose:
        print(f"  model params: {count_parameters(model):,} | device: {device}")

    train_loader, _ = make_loaders(prepared, cfg)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(1, cfg.epochs + 1):
        running = 0.0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running += loss.item() * xb.size(0)
            n += xb.size(0)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}/{cfg.epochs}  train_mse(scaled)={running / n:.6f}")

    return model, device


@torch.no_grad()
def infer(
    model: SPHNet,
    loader: DataLoader,
    prepared: PreparedData,
    device: torch.device,
    cfg: Config,
) -> InferenceResult:
    model.eval()
    preds, trues, prevs = [], [], []
    tgt_idx = prepared.target_index

    for xb, yb in loader:
        xb = xb.to(device)
        out = model(xb).cpu().numpy()
        preds.append(out)
        trues.append(yb.numpy())
        # last close in window (scaled), used as the directional reference point
        prevs.append(xb[:, -1, tgt_idx].cpu().numpy())

    y_pred_s = np.concatenate(preds)
    y_true_s = np.concatenate(trues)
    prev_s = np.concatenate(prevs)

    return InferenceResult(
        y_true_scaled=y_true_s,
        y_pred_scaled=y_pred_s,
        prev_close_scaled=prev_s,
        y_true=prepared.inverse_target(y_true_s),
        y_pred=prepared.inverse_target(y_pred_s),
        prev_close=prepared.inverse_target(prev_s),
    )
