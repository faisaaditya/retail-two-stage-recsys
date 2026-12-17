"""E04: popularitas bergulir per waktu prediksi (uji A2, docs/research.md).

Untuk tiap permintaan, popularitas dihitung dari event **semua visitor** dengan
`pred_ts - days <= timestamp < pred_ts`. Event pada atau sesudah pred_ts tidak
pernah dipakai, jadi tidak ada data dari masa depan; event visitor lain di jendela
evaluasi yang sudah terjadi sebelum pred_ts boleh dipakai (keputusan 2026-12-17).

Urutan sama dengan E01 (`baselines.item_popularity`): jumlah pembeli unik, lalu
jumlah addtocart, lalu jumlah view, lalu itemid kecil dulu. Bila jendela berisi
kurang dari k item, sisa slot diisi `fallback` (popularitas statis E01).

`days=None` berarti tanpa batas bawah: semua event sebelum pred_ts.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender, _to_frame, _top_k

DAY_MS = 86_400_000
RANKING_CACHE = 64  # jumlah (pred_ts, k) terakhir yang disimpan per recommender


class _Stream:
    """Event satu jenis, diurutkan menurut timestamp, untuk potongan jendela waktu yang cepat."""

    def __init__(self, events: pd.DataFrame, n_items: int, item_code: pd.Series):
        ev = events.sort_values("timestamp", kind="stable")
        self.ts = ev["timestamp"].to_numpy()
        self.item = item_code.loc[ev["itemid"]].to_numpy()
        self.visitor = ev["visitorid"].to_numpy()
        self.n_items = n_items

    def window(self, lo: int | None, hi: int) -> slice:
        start = 0 if lo is None else np.searchsorted(self.ts, lo, side="left")
        return slice(start, np.searchsorted(self.ts, hi, side="left"))  # hi eksklusif: timestamp < pred_ts

    def counts(self, s: slice) -> np.ndarray:
        return np.bincount(self.item[s], minlength=self.n_items)

    def unique_visitor_counts(self, s: slice) -> np.ndarray:
        pairs = np.unique(np.stack([self.item[s], self.visitor[s]]), axis=1) if s.stop > s.start else np.empty((2, 0), int)
        return np.bincount(pairs[0], minlength=self.n_items)


def recent_popularity(events: pd.DataFrame, days: int | None, fallback: Sequence[int]) -> Recommender:
    """Recommender E04. `events` = semua event yang boleh dilihat (mis. train + val bersih + jendela evaluasi)."""
    if days is not None and days < 1:
        raise ValueError(f"days harus >= 1 atau None, dapat {days}")
    items = np.sort(events["itemid"].unique())
    code = pd.Series(np.arange(len(items)), index=items)
    etype = events["event"].astype(str)
    streams = {e: _Stream(events[etype == e], len(items), code) for e in ("transaction", "addtocart", "view")}
    fallback = list(fallback)

    @lru_cache(maxsize=RANKING_CACHE)
    def ranking_at(pred_ts: int, k: int) -> tuple[int, ...]:
        """Hanya bergantung pada (pred_ts, k), jadi disimpan antar panggilan (opsi A, `docs/latency.md`)."""
        lo = None if days is None else pred_ts - days * DAY_MS
        tx, cart, view = (streams[e] for e in ("transaction", "addtocart", "view"))
        buyers = tx.unique_visitor_counts(tx.window(lo, pred_ts))
        carts = cart.counts(cart.window(lo, pred_ts))
        views = view.counts(view.window(lo, pred_ts))
        active = np.flatnonzero(buyers + carts + views)
        # lexsort: kunci terakhir paling utama -> pembeli, addtocart, view (menurun), lalu itemid (menaik)
        order = active[np.lexsort((items[active], -views[active], -carts[active], -buyers[active]))]
        return tuple(_top_k(items[order[:k]].tolist(), fallback, k))

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        lists = {v: list(ranking_at(int(t), k)) for v, t in zip(requests["visitorid"], requests["pred_ts"])}
        return _to_frame(lists)

    return recommend
