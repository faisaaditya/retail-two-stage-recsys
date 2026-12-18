"""Tests for baselines E00 to E03 on small synthetic data; the expected order is written by hand."""
import pandas as pd
import pytest

from recsys.candidates.baselines import (
    cart_echo,
    category_popularity,
    global_popularity,
    item_popularity,
    random_items,
)
from recsys.evaluation.harness import evaluate


def events(rows: list[tuple[int, str, int, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["visitorid", "event", "itemid", "timestamp"])
    df["event"] = df["event"].astype("category")
    df["transactionid"] = pd.array([1.0 if e == "transaction" else None for e in df["event"]], dtype="Float64")
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def lists(recs: pd.DataFrame) -> dict[int, list[int]]:
    return {v: g.sort_values("rank")["itemid"].tolist() for v, g in recs.groupby("visitorid")}


REQ = pd.DataFrame({"visitorid": [1, 2], "pred_ts": [100, 100]})
NO_HISTORY = events([])

# item 10: 2 buyers; item 20: 1 buyer with 3 transactions; item 30: 1 buyer + 1 addtocart;
# item 40: 0 buyers, 2 addtocart; item 50: 0 buyers, 5 views; item 60: 0 buyers, 5 views (tie -> smaller itemid first)
TRAIN = events(
    [(1, "transaction", 10, 1), (2, "transaction", 10, 2)]
    + [(3, "transaction", 20, t) for t in (3, 4, 5)]
    + [(4, "transaction", 30, 6), (5, "addtocart", 30, 7)]
    + [(6, "addtocart", 40, 8), (7, "addtocart", 40, 9)]
    + [(8, "view", 50, t) for t in range(10, 15)] + [(8, "view", 60, t) for t in range(15, 20)]
)
POP = [10, 30, 20, 40, 50, 60]


def test_item_popularity_unique_buyers_then_carts_then_views():
    # 10 (2 buyers) > 30 (1 buyer, 1 cart) > 20 (1 buyer, 0 carts; 3 transactions are not counted twice)
    # > 40 (2 carts) > 50 = 60 (5 views, tie -> itemid)
    assert item_popularity(TRAIN).tolist() == POP


def test_random_is_seeded_and_unique():
    rec = random_items(POP, seed=42)
    a, b = lists(rec(REQ, NO_HISTORY, 3)), lists(rec(REQ, NO_HISTORY, 3))
    assert a == b
    assert all(len(set(x)) == 3 and set(x) <= set(POP) for x in a.values())


def test_global_popularity_same_for_everyone():
    assert lists(global_popularity(POP)(REQ, NO_HISTORY, 3)) == {1: [10, 30, 20], 2: [10, 30, 20]}


CATEGORY = pd.Series({10: 1, 20: 2, 30: 1, 40: 2, 50: 1, 99: 3})  # 60 has no category


def test_category_popularity_uses_latest_item_category():
    # visitor 1: latest item 40 (category 2) -> [20, 40], then the E01 fill without duplicates -> [10, 30]
    # visitor 2: latest item 60 (no category) -> same as E01
    history = events([(1, "view", 50, 1), (1, "view", 40, 2), (2, "view", 10, 1), (2, "view", 60, 3)])
    out = lists(category_popularity(POP, CATEGORY)(REQ, history, 4))
    assert out[1] == [20, 40, 10, 30]
    assert out[2] == [10, 30, 20, 40]


def test_category_popularity_without_history_equals_global():
    pop = global_popularity(POP)(REQ, NO_HISTORY, 5)
    cat = category_popularity(POP, CATEGORY)(REQ, NO_HISTORY, 5)
    pd.testing.assert_frame_equal(cat, pop)


def test_cart_echo_carts_then_views_by_recency_then_fill():
    # visitor 1: cart 40 (t=1), view 50 (t=2), cart 20 (t=3), view 40 (t=4), view 99 (t=5)
    # -> latest cart first: 20, 40; latest view first: 99, (40 already in), 50; E01 fill: 10, 30
    history = events([(1, "addtocart", 40, 1), (1, "view", 50, 2), (1, "addtocart", 20, 3),
                      (1, "view", 40, 4), (1, "view", 99, 5), (1, "transaction", 77, 6)])
    out = lists(cart_echo(POP)(REQ, history, 6))
    assert out[1] == [20, 40, 99, 50, 10, 30]  # item 77 is a transaction only, not repeated
    assert out[2] == [10, 30, 20, 40, 50, 60]  # no history -> E01


def test_cart_echo_equals_global_for_buyers_without_history():
    # property tested by the E03 hypothesis: in the segment without history, E03 is exactly E01
    minute = 60_000
    window = events([(1, "view", 10, 0), (1, "transaction", 10, minute),
                     (2, "transaction", 30, 500 * minute)])
    prior = events([(2, "view", 20, 0)])
    history = pd.concat([prior, window], ignore_index=True)
    args = dict(window=window, history=history, prior=prior, k=3, max_events=99, cutoff="session", gap_minutes=30)
    _, s_echo = evaluate(cart_echo(POP), **args)
    _, s_pop = evaluate(global_popularity(POP), **args)
    assert s_echo.loc["without history", "buyers"] == 1
    assert s_echo.loc["without history", "recall@3"] == s_pop.loc["without history", "recall@3"]
    assert s_echo.loc["without history", "ndcg@3"] == pytest.approx(s_pop.loc["without history", "ndcg@3"])
    # visitor 2 has history (item 20) -> E03 differs from E01: [20, 10, 30] vs [10, 30, 20]
    assert s_echo.loc["with history", "buyers"] == 1
