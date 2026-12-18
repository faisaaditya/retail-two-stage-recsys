"""Evaluation metrics (docs/DESIGN.md, Evaluation standard).

Per buyer: Recall@K (decision D2), NDCG@K (binary relevance, log2 discount), AP@K (for MAP@K).
Over all lists: coverage and long-tail share; `head_items` defines the head items.

Per-buyer metrics take an ordered recommendation list (position 1 = best) and the
set of relevant items (unique items bought). The per-buyer average is taken in the harness.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Sequence

import pandas as pd


def _top_k(recommended: Sequence[int], k: int) -> Sequence[int]:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    top = recommended[:k]
    if len(set(top)) != len(top):
        raise ValueError("the recommendation list has duplicate items")
    return top


def recall_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Relevant items in the top K divided by the number of relevant items (not min(K, ...), D2)."""
    if not relevant:
        raise ValueError("a buyer without relevant items cannot be scored")
    rel = set(relevant)
    return sum(item in rel for item in _top_k(recommended, k)) / len(rel)


def ndcg_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """DCG of the top K (gain 1 for a relevant item, position i discounted by 1/log2(i+1)) divided by the ideal DCG.

    Ideal DCG = the first positions all hold relevant items, min(K, number of relevant items) of them.
    """
    if not relevant:
        raise ValueError("a buyer without relevant items cannot be scored")
    rel = set(relevant)
    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(_top_k(recommended, k)) if item in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / idcg


def average_precision_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """AP@K: the sum of precision@i at the positions i (<= K) that hold a relevant item,
    divided by min(K, number of relevant items). MAP@K = mean AP@K per buyer (in the harness)."""
    if not relevant:
        raise ValueError("a buyer without relevant items cannot be scored")
    rel = set(relevant)
    hits, total = 0, 0.0
    for i, item in enumerate(_top_k(recommended, k), start=1):
        if item in rel:
            hits += 1
            total += hits / i
    return total / min(k, len(rel))


# --- metrics over all recommendation lists (not per buyer)


def coverage(lists: Iterable[Sequence[int]], catalogue: Collection[int]) -> float:
    """Unique catalogue items that appear in at least one list, divided by the catalogue size.

    Recommended items that are not in the catalogue are not counted.
    """
    if not catalogue:
        raise ValueError("the catalogue is empty")
    cat = set(catalogue)
    shown = {item for items in lists for item in items}
    return len(shown & cat) / len(cat)


def long_tail_share(lists: Iterable[Sequence[int]], head: Collection[int]) -> float:
    """Per-buyer mean of the share of items in their list that are not head items (APLT).

    Empty lists are skipped. The result is NaN if every list is empty.
    """
    h = set(head)
    shares = [sum(item not in h for item in items) / len(items) for items in lists if len(items)]
    return sum(shares) / len(shares) if shares else math.nan


def head_items(popularity: pd.Series, share: float) -> set:
    """Head items: the most popular items (in descending order) that together cover `share` of total popularity.

    `popularity` = itemid -> count (for example unique buyers in train). Items with count 0 are never head.
    The item that pushes the cumulative sum over the limit is included in the head.
    """
    if not 0 < share <= 1:
        raise ValueError(f"share must be in (0, 1], got {share}")
    counts = popularity[popularity > 0].sort_values(ascending=False, kind="stable")
    cum = counts.cumsum() / counts.sum()
    n = int((cum < share).sum()) + 1
    return set(counts.index[:n])
