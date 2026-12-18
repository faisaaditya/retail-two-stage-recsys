"""Tests for point-in-time categories (R2-a) and AC7: records at or after the prediction time are not used."""
import numpy as np
import pandas as pd

from recsys.data.load import load_category_history, load_category_map
from recsys.features.category import NO_CATEGORY, CategoryIndex, category_at

HIST = pd.DataFrame({
    "itemid": [1, 1, 2, 3],
    "timestamp": [100, 200, 150, 300],
    "categoryid": [10, 11, 20, 30],
})


def test_value_strictly_before_time():
    got = category_at(HIST, [1, 1, 1, 1, 2, 3, 4], [50, 100, 101, 250, 151, 300, 999])
    # t=100 and 200 are exactly on a record: not visible yet (< at)
    assert got.tolist() == [NO_CATEGORY, NO_CATEGORY, 10, 11, 20, NO_CATEGORY, NO_CATEGORY]


def test_future_records_do_not_change_result():
    items, at = np.array([1, 2, 3]), np.array([150, 160, 400])
    before = category_at(HIST, items, at)
    # new records at or after the earliest requested time of each item (item 1: 150)
    future = pd.concat([HIST, pd.DataFrame({"itemid": [1, 2, 3, 1], "timestamp": [150, 160, 400, 500],
                                            "categoryid": [99, 98, 97, 96]})])
    assert category_at(future, items, at).tolist() == before.tolist() == [10, 20, 30]


def test_order_of_input_kept():
    got = category_at(HIST, [3, 1, 2], [400, 250, 151])
    assert got.tolist() == [30, 11, 20]


def test_history_from_sample_agrees_with_latest_map(raw_dir):
    hist = load_category_history(raw_dir)
    latest = load_category_map(raw_dir)
    items = latest.index.to_numpy()
    at = np.full(len(items), hist["timestamp"].max() + 1)
    assert (category_at(hist, items, at) == latest.to_numpy()).all()


def test_category_index_equals_category_at():
    """Option B (sort once): the result must equal category_at, including timestamp ties and time bounds."""
    rng = np.random.default_rng(0)
    n = 3_000
    hist = pd.DataFrame({"itemid": rng.integers(0, 50, n), "timestamp": rng.integers(1_000, 1_200, n),
                         "categoryid": rng.integers(0, 9, n)})  # many ties on the same (item, timestamp)
    items = np.concatenate([rng.integers(0, 60, 2_000), [1, 1, 99]])  # 50..59 and 99: no records
    at = np.concatenate([rng.integers(900, 1_300, 2_000), [1_000, 1_200, 1_100]])
    assert (CategoryIndex(hist).at(items, at) == category_at(hist, items, at)).all()
    idx = CategoryIndex(HIST)
    assert idx.at([1, 1, 1, 1, 2, 3, 4], [50, 100, 101, 250, 151, 300, 999]).tolist() == \
        category_at(HIST, [1, 1, 1, 1, 2, 3, 4], [50, 100, 101, 250, 151, 300, 999]).tolist()
    assert idx.at([], []).tolist() == []
    assert CategoryIndex(HIST.iloc[:0]).at([1], [500]).tolist() == [NO_CATEGORY]
