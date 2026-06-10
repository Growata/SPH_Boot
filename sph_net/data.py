"""Data pipeline for SPH-Net.

Implements the paper's preprocessing (Sec. IV-B-1):
  1. Ingest CSV, extract the key financial features.
  2. Forward-fill missing values.
  3. MinMax normalization (fit on the training split only, to avoid leakage).
  4. Sliding-window conversion into sequential samples.
  5. Wrap in torch Dataset / DataLoader.
"""
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

from config import Config, DATETIME_COL


class StockWindowDataset(Dataset):
    """Sliding-window dataset.

    Each sample is (window x n_features) -> scalar next-step target (scaled close).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        # X: (n_samples, window, n_features), y: (n_samples,)
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def _make_windows(
    data: np.ndarray, target: np.ndarray, window: int, horizon: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Turn a (T, F) feature array into sliding windows.

    Sample i uses rows [i, i+window) to predict target at row (i+window+horizon-1).
    """
    n = data.shape[0]
    xs, ys = [], []
    last = n - window - horizon + 1
    for i in range(last):
        xs.append(data[i : i + window])
        ys.append(target[i + window + horizon - 1])
    if not xs:
        raise ValueError(
            f"Not enough rows ({n}) for window={window}, horizon={horizon}."
        )
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def load_dataframe(csv_path: str, cfg: Config) -> pd.DataFrame:
    """Read a CSV, keep required columns, forward-fill (then back-fill) NaNs."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = [c for c in cfg.features if c not in df.columns]
    if missing:
        raise ValueError(
            f"{os.path.basename(csv_path)} is missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    if DATETIME_COL in df.columns:
        df = df.sort_values(DATETIME_COL).reset_index(drop=True)

    # Forward-fill imputation (paper Sec IV-B-1), then back-fill any leading NaNs.
    df[cfg.features] = df[cfg.features].ffill().bfill()
    return df


class PreparedData:
    """Holds the train/test tensors plus the fitted scalers for inverse-transform."""

    def __init__(
        self,
        train_ds: StockWindowDataset,
        test_ds: StockWindowDataset,
        feature_scaler: MinMaxScaler,
        target_scaler: MinMaxScaler,
        target_index: int,
        name: str,
    ):
        self.train_ds = train_ds
        self.test_ds = test_ds
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.target_index = target_index
        self.name = name

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Map scaled close prices back to original price units."""
        y_scaled = np.asarray(y_scaled).reshape(-1, 1)
        return self.target_scaler.inverse_transform(y_scaled).ravel()


def prepare_dataset(csv_path: str, cfg: Config) -> PreparedData:
    """Full pipeline: load -> split -> scale (train-fit) -> window -> Dataset."""
    name = os.path.splitext(os.path.basename(csv_path))[0]
    df = load_dataframe(csv_path, cfg)

    features = df[cfg.features].to_numpy(dtype=np.float64)
    target_index = cfg.features.index(cfg.target_col)

    # Chronological split BEFORE scaling to avoid look-ahead leakage.
    split = int(len(features) * cfg.train_ratio)
    train_raw, test_raw = features[:split], features[split:]

    feature_scaler = MinMaxScaler()
    train_scaled = feature_scaler.fit_transform(train_raw)
    test_scaled = feature_scaler.transform(test_raw)

    # Separate scaler for the target column so we can invert predictions cleanly.
    target_scaler = MinMaxScaler()
    target_scaler.fit(train_raw[:, target_index : target_index + 1])

    train_target = train_scaled[:, target_index]
    test_target = test_scaled[:, target_index]

    Xtr, ytr = _make_windows(train_scaled, train_target, cfg.window, cfg.horizon)
    Xte, yte = _make_windows(test_scaled, test_target, cfg.window, cfg.horizon)

    return PreparedData(
        train_ds=StockWindowDataset(Xtr, ytr),
        test_ds=StockWindowDataset(Xte, yte),
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        target_index=target_index,
        name=name,
    )


def make_loaders(
    prepared: PreparedData, cfg: Config
) -> Tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        prepared.train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        prepared.test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        drop_last=False,
    )
    return train_loader, test_loader


def discover_csvs(datasets_dir: str, only_1minute: bool = True) -> List[str]:
    """List CSVs in the datasets dir. By default skips the huge 1-second files."""
    paths = []
    for fn in sorted(os.listdir(datasets_dir)):
        if not fn.lower().endswith(".csv"):
            continue
        low = fn.lower()
        if only_1minute and ("1second" in low or "1s_data" in low):
            continue
        paths.append(os.path.join(datasets_dir, fn))
    return paths
