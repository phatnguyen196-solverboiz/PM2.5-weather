"""Regression, operational EPA spike alerting, and uncertainty-interval metrics."""
from __future__ import annotations

import numpy as np

from .config import EPA_UNHEALTHY_THRESHOLD, EPA_USG_THRESHOLD


def _spike_scores(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict[str, float]:
    yt = y_true >= threshold
    yp = y_pred >= threshold
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "support": int(np.sum(yt)),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_low: np.ndarray | None = None,
    y_high: np.ndarray | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bias = float(np.mean(err))

    usg = _spike_scores(y_true, y_pred, EPA_USG_THRESHOLD)
    unh = _spike_scores(y_true, y_pred, EPA_UNHEALTHY_THRESHOLD)

    out: dict[str, float] = {
        "n": int(len(y_true)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "bias": round(bias, 3),
        "usg_precision": usg["precision"],
        "usg_recall": usg["recall"],
        "usg_f1": usg["f1"],
        "usg_support": usg["support"],
        "unhealthy_precision": unh["precision"],
        "unhealthy_recall": unh["recall"],
        "unhealthy_f1": unh["f1"],
        "unhealthy_support": unh["support"],
    }
    if y_low is not None and y_high is not None:
        lo = np.asarray(y_low, dtype=float)
        hi = np.asarray(y_high, dtype=float)
        out["interval_coverage_80"] = round(float(np.mean((y_true >= lo) & (y_true <= hi))), 4)
        out["interval_width_mean"] = round(float(np.mean(hi - lo)), 3)
    return out
