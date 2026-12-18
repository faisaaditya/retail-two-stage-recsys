"""Tests for the D3 cleaning rule on small synthetic data (the threshold is small so it is easy to read)."""
import pandas as pd
import pytest

from recsys.config import read_simple_yaml
from recsys.data.clean import (
    CLEAN_CONFIG,
    clean_split,
    clean_window,
    heavy_non_buyers,
    load_max_events,
    threshold_from_train,
)

MAX = 3  # synthetic threshold: more than 3 events = heavy


def make_events(rows: list[tuple[int, str]]) -> pd.DataFrame:
    """rows = [(visitorid, event), ...]; other columns are filled as needed, same shape as load_events."""
    df = pd.DataFrame(rows, columns=["visitorid", "event"])
    df["event"] = df["event"].astype("category")
    df["itemid"] = range(len(df))
    df["timestamp"] = range(len(df))
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def visitors(df: pd.DataFrame) -> set[int]:
    return set(df["visitorid"].unique())


def test_heavy_non_buyer_rule():
    ev = make_events(
        [(1, "view")] * 5  # heavy, views only -> dropped
        + [(2, "view")] * 4 + [(2, "addtocart")]  # heavy, has an addtocart -> kept
        + [(3, "view")] * 4 + [(3, "transaction")]  # heavy, has bought -> kept
        + [(4, "view")] * MAX  # exactly at the threshold, not > threshold -> kept
        + [(5, "view")]  # light -> kept
    )
    assert list(heavy_non_buyers(ev, MAX)) == [1]
    cleaned = clean_window(ev, MAX)
    assert visitors(cleaned) == {2, 3, 4, 5}
    assert len(cleaned) == len(ev) - 5  # all events of visitor 1 are gone, the rest are intact


def test_counts_use_each_window_only():
    train = make_events(
        [(10, "view")] * 2  # 2 + 2 = 4 if combined, but not heavy per window
        + [(11, "view")] * 5  # heavy without intent in train, buys in val
        + [(12, "view")] * 4 + [(12, "addtocart")]  # has intent in train, heavy without intent in val
    )
    val = make_events(
        [(10, "view")] * 2
        + [(11, "view"), (11, "transaction")]
        + [(12, "view")] * 5
    )
    test = make_events([(13, "view")] * 10)  # heavy without intent, but test is not cleaned

    tr, va, te = clean_split(train, val, test, MAX)
    assert visitors(tr) == {10, 12}  # 11 dropped from train
    assert visitors(va) == {10, 11}  # 12 dropped from val; 11 kept because it buys in val
    assert (va["event"].astype(str) == "transaction").sum() == 1  # val buyer labels intact
    pd.testing.assert_frame_equal(te, test)


def test_clean_does_not_modify_input():
    ev = make_events([(1, "view")] * 5 + [(2, "view")])
    before = ev.copy()
    clean_window(ev, MAX)
    pd.testing.assert_frame_equal(ev, before)


def test_threshold_from_train_is_p999():
    train = make_events([(v, "view") for v in range(1000) for _ in range(1 + v % 7)])
    expected = train.groupby("visitorid").size().quantile(0.999)
    assert threshold_from_train(train) == pytest.approx(expected)


def test_repo_config_has_threshold():
    assert load_max_events() == 47
    assert read_simple_yaml(CLEAN_CONFIG)["max_events"] == 47


def test_load_max_events_rejects_missing_or_bad(tmp_path):
    missing = tmp_path / "none.yaml"
    with pytest.raises(KeyError):
        load_max_events(missing)
    bad = tmp_path / "bad.yaml"
    bad.write_text("max_events: 0\n")
    with pytest.raises(ValueError):
        load_max_events(bad)
