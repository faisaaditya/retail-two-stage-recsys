"""E04: rolling popularity at each prediction time (test of A2, docs/research.md).

For each request, popularity is computed from the events of **all visitors** with
`pred_ts - days <= timestamp < pred_ts`. Events at or after pred_ts are never
used, so there is no data from the future; other visitors' events in the evaluation
window that happened before pred_ts may be used (decision 2026-12-17).

Same order as E01 (`baselines.item_popularity`): unique buyers, then
add-to-carts, then views, then the smaller itemid first. If the window holds
fewer than k items, the remaining slots are filled from `fallback` (E01 static popularity).

`days=None` means no lower bound: every event before pred_ts.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender, _to_frame, _top_k

DAY_MS = 86_400_000
RANKING_CACHE = 64  # number of recent (pred_ts, k) pairs kept per recommender


class _Stream:
    """Events of one type, sorted by timestamp, for fast time-window slices."""

    def __init__(self, events: pd.DataFrame, n_items: int, item_code: pd.Series):
        ev = events.sort_values("timestamp", kind="stable")
        self.ts = ev["timestamp"].to_numpy()
        self.item = item_code.loc[ev["itemid"]].to_numpy()
        self.visitor = ev["visitorid"].to_numpy()
        self.n_items = n_items

    def window(self, lo: int | None, hi: int) -> slice:
        start = 0 if lo is None else np.searchsorted(self.ts, lo, side="left")
        return slice(start, np.searchsorted(self.ts, hi, side="left"))  # hi is exclusive: timestamp < pred_ts

    def counts(self, s: slice) -> np.ndarray:
        return np.bincount(self.item[s], minlength=self.n_items)

    def unique_visitor_counts(self, s: slice) -> np.ndarray:
        if s.stop > s.start:
            pairs = np.unique(np.stack([self.item[s], self.visitor[s]]), axis=1)
        else:
            pairs = np.empty((2, 0), int)
        return np.bincount(pairs[0], minlength=self.n_items)


def recent_popularity(events: pd.DataFrame, days: int | None, fallback: Sequence[int]) -> Recommender:
    """Recommender E04.

    `events` = every event that may be seen (for example clean train + val + the evaluation window).
    """
    if days is not None and days < 1:
        raise ValueError(f"days must be >= 1 or None, got {days}")
    items = np.sort(events["itemid"].unique())
    code = pd.Series(np.arange(len(items)), index=items)
    etype = events["event"].astype(str)
    streams = {e: _Stream(events[etype == e], len(items), code) for e in ("transaction", "addtocart", "view")}
    fallback = list(fallback)

    @lru_cache(maxsize=RANKING_CACHE)
    def ranking_at(pred_ts: int, k: int) -> tuple[int, ...]:
        """Depends only on (pred_ts, k), so it is cached across calls (option A, `docs/latency.md`)."""
        lo = None if days is None else pred_ts - days * DAY_MS
        tx, cart, view = (streams[e] for e in ("transaction", "addtocart", "view"))
        buyers = tx.unique_visitor_counts(tx.window(lo, pred_ts))
        carts = cart.counts(cart.window(lo, pred_ts))
        views = view.counts(view.window(lo, pred_ts))
        active = np.flatnonzero(buyers + carts + views)
        # lexsort: the last key is the primary one -> buyers, addtocart, view (descending), then itemid (ascending)
        order = active[np.lexsort((items[active], -views[active], -carts[active], -buyers[active]))]
        return tuple(_top_k(items[order[:k]].tolist(), fallback, k))

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        lists = {v: list(ranking_at(int(t), k))
                 for v, t in zip(requests["visitorid"], requests["pred_ts"], strict=False)}
        return _to_frame(lists)

    return recommend
