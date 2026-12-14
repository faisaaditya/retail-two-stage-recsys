"""Time-based train / validation / test split.

The last `test_days` days form the test window, the `val_days` before it the
validation window (labels for the ranker), and everything earlier is train.
No event appears in two windows, and later windows never feed earlier ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitBounds:
    start: pd.Timestamp
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    end: pd.Timestamp


def temporal_split(
    events: pd.DataFrame, val_days: int = 14, test_days: int = 14
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitBounds]:
    if val_days <= 0 or test_days <= 0:
        raise ValueError("val_days and test_days must be positive")
    ts = events["ts"]
    end = ts.max()
    test_start = end - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)
    if val_start <= ts.min():
        raise ValueError("data span is too short for the requested windows")
    train = events[ts < val_start]
    val = events[(ts >= val_start) & (ts < test_start)]
    test = events[ts >= test_start]
    return train, val, test, SplitBounds(ts.min(), val_start, test_start, end)


def seen_share(reference: pd.Series, target: pd.Series) -> float:
    """Share of unique ids in `target` that also appear in `reference`."""
    target_ids = pd.Index(target.unique())
    if len(target_ids) == 0:
        return float("nan")
    return float(target_ids.isin(reference.unique()).mean())
