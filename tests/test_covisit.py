"""Tests for co-visitation (E06/E07) and the paired bootstrap, on small synthetic data."""
import math

import numpy as np
import pandas as pd
import pytest

from recsys.candidates.baselines import global_popularity
from recsys.candidates.covisit import build_covisitation, covisit_lists, covisit_model, sessionize
from recsys.evaluation.compare import load_bootstrap_settings, paired_bootstrap

MIN = 60_000
UNIFORM = {"view": 1.0, "addtocart": 1.0, "transaction": 1.0}
INTENT = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}


def events(rows):
    df = pd.DataFrame(rows, columns=["visitorid", "event", "itemid", "timestamp"])
    df["event"] = df["event"].astype("category")
    df["transactionid"] = pd.array([1.0 if e == "transaction" else None for e in df["event"]], dtype="Float64")
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def lists(recs):
    return {v: g.sort_values("rank")["itemid"].tolist() for v, g in recs.groupby("visitorid")}


def table(ev, **kw):
    args = dict(gap_minutes=30, weights=UNIFORM, normalize=False, max_session_items=30, top_m=10) | kw
    return {a: dict(zip(b.tolist(), s.tolist(), strict=False)) for a, (b, s) in build_covisitation(ev, **args).items()}


# visitor 1: session {1, 2, 3} then a 60-minute gap, session {4};
# visitor 2: session {1, 2}; visitor 3: session {1, 3 (addtocart)}
EV = events(
    [(1, "view", 1, 0), (1, "view", 2, 5 * MIN), (1, "view", 3, 10 * MIN), (1, "view", 4, 70 * MIN)]
    + [(2, "view", 1, 0), (2, "view", 2, MIN)]
    + [(3, "view", 1, 0), (3, "addtocart", 3, MIN)]
)


def test_sessionize_splits_on_gap():
    s = sessionize(EV, 30)
    v1 = s[EV["visitorid"] == 1].tolist()
    assert v1[0] == v1[1] == v1[2] != v1[3]
    assert len(set(s)) == 4


def test_raw_counts_hand_computed():
    t = table(EV)
    # 1 -> 2: sessions v1 and v2 = 2; 1 -> 3: v1 and v3 = 2; 2 -> 3: v1 = 1; item 4 alone -> no pair
    assert t[1] == {2: 2.0, 3: 2.0}
    assert t[2] == {1: 2.0, 3: 1.0}
    assert 4 not in t


def test_target_weight_uses_strongest_event_in_session():
    t = table(EV, weights=INTENT)
    # 1 -> 3: v1 (view, weight 1) + v3 (addtocart, weight 3) = 4; 1 -> 2: 1 + 1 = 2
    assert t[1] == {3: 4.0, 2: 2.0}


def test_cosine_normalization():
    t = table(EV, normalize=True)
    # sessions per item: 1 -> 3, 2 -> 2, 3 -> 2; score(1 -> 2) = 2 / sqrt(3 * 2)
    assert t[1][2] == pytest.approx(2 / math.sqrt(6))


def test_session_cap_keeps_latest_items_and_top_m():
    ev = events([(1, "view", i, i * MIN) for i in range(1, 6)])  # one session, items 1..5
    t = table(ev, max_session_items=2)  # only items 4 and 5 (latest)
    assert set(t) == {4, 5}
    t2 = table(ev, top_m=1)
    assert all(len(v) == 1 for v in t2.values())


def test_covisit_lists_weight_recent_seeds_higher():
    tab = {10: (np.array([20, 30]), np.array([1.0, 1.0])), 11: (np.array([30]), np.array([1.0]))}
    # latest seed 11 (weight 1), then 10 (weight 1/2): score 30 = 1 + 0.5 = 1.5; score 20 = 0.5
    history = events([(1, "view", 10, 0), (1, "view", 11, MIN)])
    assert covisit_lists(history, tab, n_seeds=5)[1] == [30, 20]
    assert covisit_lists(history, tab, n_seeds=1)[1] == [30]  # only seed 11


REQ = pd.DataFrame({"visitorid": [1, 2], "pred_ts": [10 * MIN, 10 * MIN]})
TAB = {10: (np.array([20, 30]), np.array([2.0, 1.0]))}
HIST = events([(1, "view", 40, 0), (1, "addtocart", 10, MIN)])
FILL = global_popularity([90, 91, 92, 93])


@pytest.mark.parametrize("mode, expected", [
    ("none", [20, 30, 90, 91]),  # E06: co-visitation from seed 10 (seed 40 has no neighbours), then the fill
    ("first", [10, 40, 20, 30]),  # echo (cart 10, view 40) first, then co-visitation
    ("interleave", [10, 20, 40, 30]),  # alternating, echo first
])
def test_merge_modes(mode, expected):
    out = lists(covisit_model(TAB, n_seeds=5, echo=mode, fill=FILL, popularity=[99])(REQ, HIST, 4))
    assert out[1] == expected
    assert out[2] == [90, 91, 92, 93]  # no history: same as the fill


def test_bad_merge_mode_rejected():
    with pytest.raises(ValueError):
        covisit_model(TAB, n_seeds=5, echo="random", fill=FILL, popularity=[])


def test_paired_bootstrap_hand_checks():
    a = pd.Series([1.0, 1.0, 0.0, 0.5], index=[1, 2, 3, 4])
    b = pd.Series([0.0, 1.0, 0.0, 1.0], index=[1, 2, 3, 4])
    r = paired_bootstrap(a, b, samples=2000, seed=1)
    # difference per buyer: +1, 0, 0, -0.5 -> mean 0.125; 1 win, 1 loss
    assert r.mean == pytest.approx(0.125) and (r.wins, r.losses, r.n) == (1, 1, 4)
    assert r.low <= r.mean <= r.high
    same = paired_bootstrap(b, b, samples=100, seed=1)
    assert same.low == same.high == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap(a, b.drop(4), samples=10, seed=1)


def test_repo_bootstrap_settings():
    assert load_bootstrap_settings() == (5000, 42)
