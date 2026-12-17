"""Kategori item per waktu (keputusan R2-a, 2026-12-17; `docs/DESIGN.md`, Rancangan ranker).

`category_at` mengambil, untuk tiap pasangan (itemid, at), nilai `categoryid` terakhir
yang tercatat dengan timestamp **< at**. Catatan pada atau sesudah `at` tidak pernah
dipakai. Item tanpa catatan sebelum `at` mendapat -1 (tanpa kategori).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NO_CATEGORY = -1


def category_at(history: pd.DataFrame, itemid: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Kategori tiap `itemid[i]` pada waktu `at[i]` (ms), dari `history` [itemid, timestamp, categoryid]."""
    itemid = np.asarray(itemid, dtype="int64")
    at = np.asarray(at, dtype="int64")
    if len(itemid) != len(at):
        raise ValueError("itemid dan at harus sama panjang")
    if len(itemid) == 0:
        return np.empty(0, dtype="int64")
    left = pd.DataFrame({"row": np.arange(len(itemid)), "itemid": itemid, "at": at}).sort_values("at", kind="stable")
    right = history[["itemid", "timestamp", "categoryid"]].sort_values("timestamp", kind="stable")
    merged = pd.merge_asof(left, right, left_on="at", right_on="timestamp", by="itemid",
                           direction="backward", allow_exact_matches=False)
    out = np.full(len(itemid), NO_CATEGORY, dtype="int64")
    found = merged["categoryid"].notna().to_numpy()
    out[merged["row"].to_numpy()[found]] = merged["categoryid"].to_numpy()[found].astype("int64")
    return out
