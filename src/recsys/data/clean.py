"""Buang visitor berat yang tidak pernah addtocart atau transaction (keputusan D3).

Aturan (docs/DESIGN.md, bagian Evaluation standard; docs/bot-threshold.md):

- Ambang `max_events` = p99,9 event per visitor di jendela train, disimpan di
  configs/clean.yaml. Nilainya diambil dari train saja dan dipakai untuk train dan validation.
- Train dan validation dibersihkan dengan aturan yang sama: visitor dibuang dari
  satu jendela bila di jendela itu ia punya lebih dari `max_events` event dan
  tidak pernah addtocart atau transaction. Jumlah event dan syarat
  addtocart/transaction dihitung di jendela itu sendiri.
- Test tidak dibersihkan; semua pembeli test dievaluasi.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.config import CONFIG_DIR, read_simple_yaml

CLEAN_CONFIG = CONFIG_DIR / "clean.yaml"
INTENT_EVENTS = ("addtocart", "transaction")


def load_max_events(path: Path = CLEAN_CONFIG) -> int:
    """Baca `max_events` dari config; tidak ada nilai default di kode."""
    cfg = read_simple_yaml(path)
    if "max_events" not in cfg:
        raise KeyError(f"max_events tidak ada di {path}")
    if cfg["max_events"] < 1:
        raise ValueError(f"max_events harus >= 1, dapat {cfg['max_events']}")
    return cfg["max_events"]


def threshold_from_train(train: pd.DataFrame, q: float = 0.999) -> float:
    """Persentil `q` event per visitor di jendela train (cara angka di configs/clean.yaml dihitung)."""
    return float(train.groupby("visitorid").size().quantile(q))


def heavy_non_buyers(events: pd.DataFrame, max_events: int) -> pd.Index:
    """Visitor dengan > `max_events` event di `events` dan tanpa addtocart/transaction di `events`."""
    counts = events.groupby("visitorid").size()
    heavy = counts.index[counts > max_events]
    intent = events.loc[events["event"].astype(str).isin(INTENT_EVENTS), "visitorid"].unique()
    return heavy.difference(pd.Index(intent))


def clean_window(events: pd.DataFrame, max_events: int) -> pd.DataFrame:
    """Buang semua event milik `heavy_non_buyers` dari satu jendela."""
    drop = heavy_non_buyers(events, max_events)
    return events[~events["visitorid"].isin(drop)]


def clean_split(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, max_events: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bersihkan train dan validation, masing-masing dihitung di jendelanya sendiri; test dikembalikan utuh."""
    return clean_window(train, max_events), clean_window(val, max_events), test
