"""Tests for the E08 candidates and ranker features, including the AC7 leakage test. Time in days (DAY)."""
import numpy as np
import pandas as pd

from recsys.candidates.covisit import build_covisitation, covisit_model
from recsys.candidates.recent import DAY_MS as DAY
from recsys.candidates.recent import recent_popularity
from recsys.evaluation.harness import history_before
from recsys.features.build import FEATURES, FeatureContext, build_features, candidates, e07_first_model

W = {"view": 1.0, "addtocart": 1.0, "transaction": 1.0}


def events(rows):
    df = pd.DataFrame(rows, columns=["visitorid", "event", "itemid", "timestamp"])
    df["event"] = df["event"].astype("category")
    df["transactionid"] = pd.array([1.0 if e == "transaction" else None for e in df["event"]], dtype="Float64")
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


# before the window (days 1-5): co-view sessions 1-2-3, 2-4, a purchase of item 5
PAST = events(
    [(100, "view", i, 1 * DAY + i) for i in (1, 2, 3)]
    + [(101, "view", i, 2 * DAY + i) for i in (2, 4)]
    + [(102, "transaction", 5, 3 * DAY), (103, "transaction", 5, 3 * DAY), (104, "view", 6, 4 * DAY)]
)
# window: buyer 1 has history (view 1, cart 2), buyer 2 has no history; pred_ts = day 10
WINDOW = events(
    [(1, "view", 1, 8 * DAY), (1, "addtocart", 2, 8 * DAY + 5), (105, "transaction", 6, 9 * DAY),
     (106, "view", 6, 9 * DAY + 1)]
)
REQ = pd.DataFrame({"visitorid": [1, 2], "pred_ts": [10 * DAY, 10 * DAY]})
CATS = pd.DataFrame({"itemid": [1, 2, 3, 4, 5, 6], "timestamp": [0] * 6, "categoryid": [7, 7, 8, 7, 9, 7]})
# after or exactly at pred_ts: none of this may be visible
FUTURE = events(
    [(200 + j, "transaction", 4, 10 * DAY + j) for j in range(5)]
    + [(1, "view", 3, 10 * DAY), (2, "transaction", 6, 11 * DAY), (300, "view", 99, 12 * DAY)]
)
FUTURE_CATS = pd.DataFrame({"itemid": [1, 2, 4, 6], "timestamp": [10 * DAY, 10 * DAY, 11 * DAY, 10 * DAY],
                            "categoryid": [50, 51, 52, 53]})


def ctx(visible, cats=CATS, static=(5, 6, 1)):
    table = build_covisitation(PAST, gap_minutes=30, weights=W, normalize=False, max_session_items=30, top_m=10)
    return FeatureContext(visible=visible, static=list(static), table=table, n_seeds=5, recent_days=7,
                          gap_minutes=30, categories=cats)


def hist(visible):
    targets = REQ.assign(relevant=[frozenset(), frozenset()])
    return history_before(visible, targets)


VISIBLE = pd.concat([PAST, WINDOW], ignore_index=True)


def test_candidates_equal_e07_first():
    c = ctx(VISIBLE)
    h = hist(VISIBLE)
    ref = covisit_model(c.table, 5, "first", recent_popularity(VISIBLE, 7, c.static), c.static)(REQ, h, 6)
    got = e07_first_model(c)(REQ, h, 6)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), ref.reset_index(drop=True), check_dtype=False)
    cands = candidates(REQ, h, c, 6)
    assert cands.loc[cands["visitorid"] == 1, "itemid"].tolist()[:2] == [2, 1]  # echo: addtocart first
    assert cands.loc[cands["visitorid"] == 1, "src"].tolist()[:3] == [0, 0, 1]
    assert cands.loc[cands["visitorid"] == 2, "src"].eq(2).iloc[0]  # no history: rolling fill


def test_feature_values_by_hand():
    f = build_features(REQ, hist(VISIBLE), ctx(VISIBLE), 6).set_index(["visitorid", "itemid"])
    assert list(f.columns) == ["pred_ts", *FEATURES]
    r = f.loc[(1, 2)]
    assert (r["u_views"], r["u_carts"], r["ui_carts"], r["ui_echo_pos"], r["u_sessions"]) == (1, 1, 1, 1, 1)
    assert r["u_hours_since_last"] == (2 * DAY - 5) / 3_600_000
    # item 3: neighbour of item 1 and item 2 (seed 1 = item 2, the latest; seed 2 = item 1)
    r3 = f.loc[(1, 3)]
    assert (r3["cv_score"], r3["cv_max"], r3["cv_seeds"], r3["cv_best_seed"]) == (1 + 1 / 2, 1, 2, 1)
    # item 6 in the 7 days before day 10: 1 buyer, 2 viewers (days 4 and 9);
    # item 5 bought exactly on day 3 = inclusive lower bound (same as E04)
    r6 = f.loc[(2, 6)]
    assert (r6["i_buyers_7d"], r6["i_viewers_7d"], r6["i_conv_7d"], r6["i_static_rank"]) == (1, 2, 0.5, 2)
    assert f.loc[(2, 5), "i_buyers_7d"] == 2
    # category: item 2 and buyer 1's latest item (item 2) are both category 7; item 3 is category 8
    assert (r["c_known"], r["c_same_as_latest"], r["c_user_events"]) == (1, 1, 2)
    assert f.loc[(1, 3), "c_same_as_latest"] == 0
    assert f.loc[(2, 6), "c_buys_7d"] == 1  # purchase of item 6 (category 7) on day 9
    assert np.isnan(f.loc[(2, 6), "c_same_as_latest"])  # no history


def test_future_events_and_categories_do_not_change_features():
    before = build_features(REQ, hist(VISIBLE), ctx(VISIBLE), 6)
    visible = pd.concat([VISIBLE, FUTURE], ignore_index=True)
    after = build_features(REQ, hist(visible), ctx(visible, pd.concat([CATS, FUTURE_CATS])), 6)
    pd.testing.assert_frame_equal(before, after)


def test_window_cache_gives_same_features_as_fresh_context():
    """Option A: 7-day statistics are cached per pred_ts.

    Results equal a fresh context, also after the cache is full.
    """
    from recsys.features.build import WINDOW_CACHE

    c = ctx(VISIBLE)
    reqs = [REQ.assign(pred_ts=(10 + 2 * d) * DAY + j) for d in range(WINDOW_CACHE + 2) for j in (0, 1)]
    for r in reqs + reqs[:2]:  # an old pred_ts is recomputed after it leaves the cache
        got = build_features(r, hist(VISIBLE), c, 6)
        pd.testing.assert_frame_equal(got, build_features(r, hist(VISIBLE), ctx(VISIBLE), 6))
    assert len(c._windows) == WINDOW_CACHE
    batch = pd.concat(reqs[:3], ignore_index=True).drop_duplicates("visitorid", keep="last")
    pd.testing.assert_frame_equal(build_features(batch, hist(VISIBLE), c, 6),
                                  build_features(batch, hist(VISIBLE), ctx(VISIBLE), 6))
