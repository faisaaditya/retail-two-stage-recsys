"""Baseline E00 sampai E03 (docs/experiments.md).

Semua baseline memakai antarmuka harness: `recommend(requests, history, k)` dengan
`requests` [visitorid, pred_ts] dan `history` berisi event pembeli itu sendiri
sebelum waktu prediksi. Popularitas dihitung pemanggil dari jendela train lewat
`item_popularity`, sebelum evaluasi.

- E00 `random_items`: k item acak dari katalog train, seed tetap.
- E01 `global_popularity`: urutan `item_popularity` yang sama untuk semua pembeli.
- E02 `category_popularity`: item terpopuler di kategori item paling baru di history
  pembeli; sisa slot diisi E01. Tanpa history, atau item terbarunya tanpa kategori: sama dengan E01.
- E03 `cart_echo`: item yang pernah addtocart di history (paling baru dulu), lalu item
  yang pernah dilihat (paling baru dulu); sisa slot diisi E01.
- E04 ada di `recent.py` (popularitas bergulir); E05 = `cart_echo` dengan isian E04.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

Recommender = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]


def item_popularity(train: pd.DataFrame) -> pd.Index:
    """Item train diurutkan menurut jumlah pembeli unik, lalu jumlah addtocart, lalu jumlah view, lalu itemid."""
    etype = train["event"].astype(str)
    buyers = train[etype == "transaction"].groupby("itemid")["visitorid"].nunique()
    carts = train[etype == "addtocart"].groupby("itemid").size()
    views = train[etype == "view"].groupby("itemid").size()
    items = pd.Index(train["itemid"].unique())
    score = pd.DataFrame({
        "buyers": buyers.reindex(items, fill_value=0),
        "carts": carts.reindex(items, fill_value=0),
        "views": views.reindex(items, fill_value=0),
    }, index=items).rename_axis("itemid").reset_index()
    order = score.sort_values(["buyers", "carts", "views", "itemid"], ascending=[False, False, False, True])
    return pd.Index(order["itemid"].to_numpy(), name="itemid")


def _top_k(preferred: Iterable[int], fallback: Sequence[int], k: int) -> list[int]:
    """Ambil item dari `preferred` lalu `fallback`, tanpa duplikat, sampai k item."""
    out: list[int] = []
    seen: set[int] = set()
    for item in (*preferred, *fallback):
        if item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) == k:
                break
    return out


def _to_frame(lists: dict[int, list[int]]) -> pd.DataFrame:
    rows = [(v, item, r) for v, items in lists.items() for r, item in enumerate(items, start=1)]
    return pd.DataFrame(rows, columns=["visitorid", "itemid", "rank"])


def _latest_first(history: pd.DataFrame) -> pd.DataFrame:
    return history.sort_values(["visitorid", "timestamp"], ascending=[True, False], kind="stable")


def random_items(catalogue: Sequence[int], seed: int) -> Recommender:
    """E00: k item acak tanpa pengembalian untuk tiap pembeli; urutan pembeli mengikuti requests."""
    items = np.asarray(catalogue)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        return _to_frame({v: rng.choice(items, size=min(k, len(items)), replace=False).tolist()
                          for v in requests["visitorid"]})

    return recommend


def global_popularity(popularity: Sequence[int]) -> Recommender:
    """E01: daftar popularitas yang sama untuk semua pembeli."""
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        return _to_frame({v: ranking[:k] for v in requests["visitorid"]})

    return recommend


def category_popularity(popularity: Sequence[int], category_of: pd.Series) -> Recommender:
    """E02: item terpopuler di kategori item paling baru di history; sisa slot diisi E01.

    `category_of` = itemid -> categoryid (`recsys.data.load.load_category_map`).
    """
    ranking = list(popularity)
    known = category_of.reindex(ranking).dropna()  # urutan popularitas tetap terjaga di dalam tiap kategori
    by_category = {int(c): group.index.tolist() for c, group in known.groupby(known)}

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        latest = _latest_first(history).drop_duplicates("visitorid").set_index("visitorid")["itemid"]
        lists = {}
        for v in requests["visitorid"]:
            item = latest.get(v)
            cat = category_of.get(item) if item is not None else None
            preferred = by_category.get(int(cat), []) if cat is not None else []
            lists[v] = _top_k(preferred, ranking, k)
        return _to_frame(lists)

    return recommend


def echo_lists(history: pd.DataFrame) -> dict[int, list[int]]:
    """Per visitor: item addtocart (paling baru dulu), lalu item view (paling baru dulu), tanpa duplikat."""
    h = _latest_first(history)
    etype = h["event"].astype(str)
    carts = h[etype == "addtocart"].groupby("visitorid", sort=False)["itemid"].agg(list)
    views = h[etype == "view"].groupby("visitorid", sort=False)["itemid"].agg(list)
    out = {}
    for v in set(carts.index) | set(views.index):
        out[v] = list(dict.fromkeys((*carts.get(v, []), *views.get(v, []))))
    return out


def cart_echo(popularity: Sequence[int], fill: Recommender | None = None) -> Recommender:
    """E03: item addtocart di history (paling baru dulu), lalu item view (paling baru dulu), lalu isian.

    Isian default = E01 (`popularity`). Bila `fill` diberikan (mis. E04), sisa slot diisi daftar
    `fill` milik pembeli itu, lalu `popularity` bila masih kurang (E05).
    """
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        echo = echo_lists(history)
        extra: dict[int, list[int]] = {}
        if fill is not None:
            # 2k item isian cukup: paling banyak k di antaranya sudah ada di daftar echo
            f = fill(requests, history, 2 * k).sort_values(["visitorid", "rank"])
            extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
        lists = {
            v: _top_k(echo.get(v, []), [*extra.get(v, []), *ranking], k)
            for v in requests["visitorid"]
        }
        return _to_frame(lists)

    return recommend
