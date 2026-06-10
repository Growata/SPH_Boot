"""Evaluation metrics for SPH-Net (paper Sec. IV-B-3).

Regression:     MSE (Eq. 12), R^2 (Eq. 13)
Classification: directional up/down via confusion matrix ->
                precision (Eq. 14), accuracy (Eq. 15), recall (Eq. 16)
"""
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class RegressionMetrics:
    mse: float
    r2: float

    def as_dict(self) -> Dict[str, float]:
        return {"MSE": self.mse, "R2": self.r2}


@dataclass
class ClassificationMetrics:
    precision: float
    accuracy: float
    recall: float
    tp: int
    tn: int
    fp: int
    fn: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "Precision": self.precision,
            "Accuracy": self.accuracy,
            "Recall": self.recall,
        }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mse = float(np.mean((y_true - y_pred) ** 2))  # Eq. 12

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0  # Eq. 13
    return RegressionMetrics(mse=mse, r2=r2)


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, prev_close: np.ndarray
) -> ClassificationMetrics:
    """Directional accuracy.

    Direction is computed relative to the last observed close in each window:
      up   (positive class) if next price  > prev_close
      down (negative class) otherwise.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    prev_close = np.asarray(prev_close, dtype=np.float64)

    true_up = y_true > prev_close
    pred_up = y_pred > prev_close

    tp = int(np.sum(true_up & pred_up))
    tn = int(np.sum(~true_up & ~pred_up))
    fp = int(np.sum(~true_up & pred_up))
    fn = int(np.sum(true_up & ~pred_up))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0          # Eq. 14
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0  # Eq. 15
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0             # Eq. 16

    return ClassificationMetrics(
        precision=precision,
        accuracy=accuracy,
        recall=recall,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )
