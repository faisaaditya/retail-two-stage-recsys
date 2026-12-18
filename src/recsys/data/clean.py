"""Remove heavy visitors who never add to cart or buy (decision D3).

Rules (docs/DESIGN.md, Evaluation standard; docs/bot-threshold.md):

- The threshold `max_events` = p99.9 of events per visitor in the train window, stored in
  configs/clean.yaml. It is taken from train only and used for train and validation.
- Train and validation are cleaned with the same rule: a visitor is removed from
  a window if, in that window, they have more than `max_events` events and
  never add to cart or buy. The event count and the addtocart/transaction
  condition are counted in that window itself.
- Test is not cleaned; every test buyer is evaluated.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.config import CONFIG_DIR, read_simple_yaml

CLEAN_CONFIG = CONFIG_DIR / "clean.yaml"
INTENT_EVENTS = ("addtocart", "transaction")


def load_max_events(path: Path = CLEAN_CONFIG) -> int:
    """Read `max_events` from the config; there is no default value in the code."""
    cfg = read_simple_yaml(path)
    if "max_events" not in cfg:
        raise KeyError(f"max_events is missing from {path}")
    if cfg["max_events"] < 1:
        raise ValueError(f"max_events must be >= 1, got {cfg['max_events']}")
    return cfg["max_events"]


def threshold_from_train(train: pd.DataFrame, q: float = 0.999) -> float:
    """Percentile `q` of events per visitor in the train window (how the number in configs/clean.yaml is computed)."""
    return float(train.groupby("visitorid").size().quantile(q))


def heavy_non_buyers(events: pd.DataFrame, max_events: int) -> pd.Index:
    """Visitors with > `max_events` events in `events` and no addtocart/transaction in `events`."""
    counts = events.groupby("visitorid").size()
    heavy = counts.index[counts > max_events]
    intent = events.loc[events["event"].astype(str).isin(INTENT_EVENTS), "visitorid"].unique()
    return heavy.difference(pd.Index(intent))


def clean_window(events: pd.DataFrame, max_events: int) -> pd.DataFrame:
    """Remove every event of `heavy_non_buyers` from one window."""
    drop = heavy_non_buyers(events, max_events)
    return events[~events["visitorid"].isin(drop)]


def clean_split(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, max_events: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean train and validation, each counted in its own window; test is returned unchanged."""
    return clean_window(train, max_events), clean_window(val, max_events), test
