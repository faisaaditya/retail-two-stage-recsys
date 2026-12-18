"""Baselines E00 to E03 (docs/experiments.md).

Every baseline uses the harness interface: `recommend(requests, history, k)` with
`requests` [visitorid, pred_ts] and `history` holding the buyer's own events
before the prediction time. The caller computes popularity from the train window with
`item_popularity`, before evaluation.

- E00 `random_items`: k random items from the train catalogue, fixed seed.
- E01 `global_popularity`: the same `item_popularity` order for every buyer.
- E02 `category_popularity`: the most popular items in the category of the latest item in the
  buyer's history; remaining slots are filled with E01. Without history, or if the latest item has
  no category: same as E01.
- E03 `cart_echo`: items added to cart in the history (most recent first), then items
  viewed (most recent first); remaining slots are filled with E01.
- E04 is in `recent.py` (rolling popularity); E05 = `cart_echo` filled with E04.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

Recommender = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]


def item_popularity(train: pd.DataFrame) -> pd.Index:
    """Train items sorted by unique buyers, then add-to-carts, then views, then itemid."""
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
    """Take items from `preferred`, then `fallback`, without duplicates, up to k items."""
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
    """E00: k random items without replacement for each buyer; buyers follow the order of requests."""
    items = np.asarray(catalogue)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        return _to_frame({v: rng.choice(items, size=min(k, len(items)), replace=False).tolist()
                          for v in requests["visitorid"]})

    return recommend


def global_popularity(popularity: Sequence[int]) -> Recommender:
    """E01: the same popularity list for every buyer."""
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        return _to_frame({v: ranking[:k] for v in requests["visitorid"]})

    return recommend


def category_popularity(popularity: Sequence[int], category_of: pd.Series) -> Recommender:
    """E02: the most popular items in the category of the latest history item; remaining slots are filled with E01.

    `category_of` = itemid -> categoryid (`recsys.data.load.load_category_map`).
    """
    ranking = list(popularity)
    known = category_of.reindex(ranking).dropna()  # popularity order is kept inside each category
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
    """Per visitor: addtocart items (most recent first), then viewed items (most recent first), without duplicates."""
    h = _latest_first(history)
    etype = h["event"].astype(str)
    carts = h[etype == "addtocart"].groupby("visitorid", sort=False)["itemid"].agg(list)
    views = h[etype == "view"].groupby("visitorid", sort=False)["itemid"].agg(list)
    out = {}
    for v in set(carts.index) | set(views.index):
        out[v] = list(dict.fromkeys((*carts.get(v, []), *views.get(v, []))))
    return out


def cart_echo(popularity: Sequence[int], fill: Recommender | None = None) -> Recommender:
    """E03: addtocart items in the history (most recent first), then viewed items (most recent first), then the fill.

    The default fill is E01 (`popularity`). If `fill` is given (for example E04), remaining slots are filled
    from that buyer's `fill` list, then from `popularity` if still short (E05).
    """
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        echo = echo_lists(history)
        extra: dict[int, list[int]] = {}
        if fill is not None:
            # 2k fill items are enough: at most k of them are already in the echo list
            f = fill(requests, history, 2 * k).sort_values(["visitorid", "rank"])
            extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
        lists = {
            v: _top_k(echo.get(v, []), [*extra.get(v, []), *ranking], k)
            for v in requests["visitorid"]
        }
        return _to_frame(lists)

    return recommend
