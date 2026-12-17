"""Tes E04 (popularitas bergulir) dan E05 (cart-echo dengan isian E04). Waktu dalam hari (DAY)."""
import pandas as pd
import pytest

from recsys.candidates.baselines import cart_echo
from recsys.candidates.recent import DAY_MS as DAY
from recsys.candidates.recent import recent_popularity


def events(rows: list[tuple[int, str, int, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["visitorid", "event", "itemid", "timestamp"])
    df["event"] = df["event"].astype("category")
    df["transactionid"] = pd.array([1.0 if e == "transaction" else None for e in df["event"]], dtype="Float64")
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def lists(recs: pd.DataFrame) -> dict[int, list[int]]:
    return {v: g.sort_values("rank")["itemid"].tolist() for v, g in recs.groupby("visitorid")}


def req(*pairs: tuple[int, int]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["visitorid", "pred_ts"])


NO_HISTORY = events([])
FALLBACK = [90, 91, 92]

# hari 1: item 10 dibeli 3 visitor (lama); hari 9: item 20 dibeli 2 visitor; hari 9: item 30 dibeli 1 visitor
# hari 10: item 40 dibeli 5 visitor (pada/sesudah pred_ts = hari 10, tidak boleh terlihat)
EV = events(
    [(v, "transaction", 10, 1 * DAY) for v in (1, 2, 3)]
    + [(v, "transaction", 20, 9 * DAY) for v in (4, 5)]
    + [(6, "transaction", 30, 9 * DAY)]
    + [(v, "transaction", 40, 10 * DAY) for v in (7, 8, 9, 10, 11)]
)


def test_window_counts_only_recent_unique_buyers():
    # jendela 3 hari sebelum hari 10: hanya hari 7 s.d. < 10 -> 20 (2 pembeli), 30 (1); item 10 terlalu lama
    out = lists(recent_popularity(EV, days=3, fallback=FALLBACK)(req((1, 10 * DAY)), NO_HISTORY, 4))
    assert out[1] == [20, 30, 90, 91]  # kurang dari k -> diisi fallback


def test_unbounded_window_uses_everything_before_prediction():
    out = lists(recent_popularity(EV, days=None, fallback=FALLBACK)(req((1, 10 * DAY)), NO_HISTORY, 3))
    assert out[1] == [10, 20, 30]  # 10 punya 3 pembeli; 40 (tepat di pred_ts) tidak terlihat


def test_no_future_events_affect_ranking():
    # menambah event pada dan sesudah pred_ts tidak mengubah hasil
    future = events([(v, "transaction", 50, t) for v, t in ((20, 10 * DAY), (21, 11 * DAY), (22, 30 * DAY))])
    base = recent_popularity(EV, days=7, fallback=FALLBACK)(req((1, 10 * DAY)), NO_HISTORY, 5)
    more = recent_popularity(pd.concat([EV, future], ignore_index=True), days=7, fallback=FALLBACK)(
        req((1, 10 * DAY)), NO_HISTORY, 5)
    pd.testing.assert_frame_equal(base, more)


def test_window_lower_bound_is_inclusive():
    # jendela 1 hari sebelum hari 10 = [hari 9, hari 10): pembelian hari 9 ikut terhitung
    out = lists(recent_popularity(EV, days=1, fallback=FALLBACK)(req((1, 10 * DAY)), NO_HISTORY, 2))
    assert out[1] == [20, 30]


def test_each_request_uses_its_own_prediction_time():
    # pred hari 2: hanya item 10 yang terlihat; pred hari 12: item 40 (5 pembeli) memimpin
    out = lists(recent_popularity(EV, days=None, fallback=FALLBACK)(req((1, 2 * DAY), (2, 12 * DAY)), NO_HISTORY, 2))
    assert out[1] == [10, 90]
    assert out[2] == [40, 10]


def test_ties_broken_by_carts_then_views_then_itemid():
    ev = events([(1, "transaction", 60, DAY), (2, "transaction", 70, DAY), (3, "transaction", 80, DAY),
                 (4, "addtocart", 80, DAY), (5, "view", 70, DAY)])
    out = lists(recent_popularity(ev, days=None, fallback=FALLBACK)(req((1, 2 * DAY)), NO_HISTORY, 3))
    assert out[1] == [80, 70, 60]  # sama-sama 1 pembeli: 80 (cart) > 70 (view) > 60


def test_one_buyer_with_many_transactions_counts_once():
    ev = events([(1, "transaction", 60, DAY)] * 4 + [(2, "transaction", 70, DAY), (3, "transaction", 70, DAY)])
    out = lists(recent_popularity(ev, days=None, fallback=FALLBACK)(req((1, 2 * DAY)), NO_HISTORY, 2))
    assert out[1] == [70, 60]


def test_bad_days_rejected():
    with pytest.raises(ValueError):
        recent_popularity(EV, days=0, fallback=FALLBACK)


def test_cart_echo_with_recent_fill():
    # E05: echo dulu (cart 30, view 99), lalu isian E04 per pembeli tanpa duplikat (20, 30 sudah ada), lalu E01
    history = events([(1, "view", 99, 2 * DAY), (1, "addtocart", 30, 3 * DAY)])
    model = cart_echo(FALLBACK, fill=recent_popularity(EV, days=3, fallback=FALLBACK))
    out = lists(model(req((1, 10 * DAY), (2, 10 * DAY)), history, 5))
    assert out[1] == [30, 99, 20, 90, 91]
    assert out[2] == [20, 30, 90, 91, 92]  # tanpa history -> sama dengan E04
