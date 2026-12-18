"""Point-in-time item categories (decision R2-a, 2026-12-17; `docs/DESIGN.md`, ranker design).

`category_at` takes, for each pair (itemid, at), the last `categoryid` value
recorded with timestamp **< at**. Records at or after `at` are never
used. Items with no record before `at` get -1 (no category).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NO_CATEGORY = -1


def category_at(history: pd.DataFrame, itemid: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Category of each `itemid[i]` at time `at[i]` (ms), from `history` [itemid, timestamp, categoryid]."""
    itemid = np.asarray(itemid, dtype="int64")
    at = np.asarray(at, dtype="int64")
    if len(itemid) != len(at):
        raise ValueError("itemid and at must have the same length")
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


class CategoryIndex:
    """Same as `category_at`, but the history is sorted only once (option B, `docs/latency.md`, 2026-12-17).

    Records are stable-sorted by (itemid, timestamp), then each query (itemid, at) is looked up with
    one `searchsorted` over the combined key itemid * (span + 1) + (timestamp - t0). Result = the last
    record with timestamp < at (timestamp ties: the last row in input order, the same as
    `merge_asof` in `category_at`). If the key could exceed int64, fall back to `category_at`.
    """

    def __init__(self, history: pd.DataFrame):
        h = history[["itemid", "timestamp", "categoryid"]]
        self._history = h
        item = h["itemid"].to_numpy(dtype="int64")
        ts = h["timestamp"].to_numpy(dtype="int64")
        self._fallback = len(h) == 0 or item.min() < 0
        if self._fallback:
            return
        self._t0 = int(ts.min())
        self._span = int(ts.max()) - self._t0 + 1  # relative time is clipped to [0, span]
        if (int(item.max()) + 1) * (self._span + 1) >= np.iinfo("int64").max:
            self._fallback = True
            return
        order = np.lexsort((ts, item))  # stable: item then timestamp, ties keep input order
        self._key = item[order] * (self._span + 1) + (ts[order] - self._t0)
        self._item = item[order]
        self._cat = h["categoryid"].to_numpy(dtype="int64")[order]

    def at(self, itemid: np.ndarray, at: np.ndarray) -> np.ndarray:
        itemid = np.asarray(itemid, dtype="int64")
        at = np.asarray(at, dtype="int64")
        if len(itemid) != len(at):
            raise ValueError("itemid and at must have the same length")
        if self._fallback or (len(itemid) and itemid.min() < 0):
            return category_at(self._history, itemid, at)
        rel = np.clip(at - self._t0, 0, self._span)
        pos = np.searchsorted(self._key, itemid * (self._span + 1) + rel, side="left") - 1
        out = np.full(len(itemid), NO_CATEGORY, dtype="int64")
        ok = pos >= 0
        ok[ok] = self._item[pos[ok]] == itemid[ok]
        out[ok] = self._cat[pos[ok]]
        return out
