"""Purged expanding-window walk-forward validation splits.

Enforces a purge gap of `horizon` hours between the last training origin timestamp and the
first validation origin timestamp so NO training target `y(t + horizon)` leaks into validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    train_idx: pd.Index
    val_idx: pd.Index


def walk_forward_splits(
    df: pd.DataFrame,
    horizon: int,
    n_folds: int = 6,
    val_days: int = 60,
    min_train_days: int = 365,
) -> list[Fold]:
    """Build chronological expanding-window folds with an explicit `horizon`-hour purge gap."""
    ts = pd.to_datetime(df["ts"])
    t_min, t_max = ts.min(), ts.max()
    total_days = (t_max - t_min).total_seconds() / 86400.0
    if total_days < min_train_days + val_days:
        # Adapt gracefully for shorter synthetic/test datasets
        min_train_days = max(14, int(total_days * 0.5))
        val_days = max(5, int((total_days - min_train_days) / max(1, n_folds)))

    eval_span = pd.Timedelta(days=val_days * n_folds)
    first_val_start = max(t_min + pd.Timedelta(days=min_train_days), t_max - eval_span)
    purge = pd.Timedelta(hours=horizon)

    folds: list[Fold] = []
    for i in range(n_folds):
        val_start = first_val_start + pd.Timedelta(days=val_days * i)
        val_end = (
            t_max + pd.Timedelta(hours=1)
            if i == n_folds - 1
            else val_start + pd.Timedelta(days=val_days)
        )
        train_cutoff = val_start - purge
        train_idx = df.index[ts <= train_cutoff]
        val_idx = df.index[(ts >= val_start) & (ts < val_end)]
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue
        assert ts.loc[train_idx].max() + purge <= ts.loc[val_idx].min(), "Purge gap violated!"
        folds.append(
            Fold(
                fold_id=len(folds) + 1,
                train_end=ts.loc[train_idx].max(),
                val_start=ts.loc[val_idx].min(),
                val_end=ts.loc[val_idx].max(),
                train_idx=train_idx,
                val_idx=val_idx,
            )
        )
    if not folds:
        raise ValueError("Not enough time span to create walk-forward folds.")
    return folds
