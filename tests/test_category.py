"""Tes kategori per waktu (R2-a) dan AC7: catatan pada atau sesudah waktu prediksi tidak dipakai."""
import numpy as np
import pandas as pd

from recsys.data.load import load_category_history, load_category_map
from recsys.features.category import NO_CATEGORY, category_at

HIST = pd.DataFrame({
    "itemid": [1, 1, 2, 3],
    "timestamp": [100, 200, 150, 300],
    "categoryid": [10, 11, 20, 30],
})


def test_value_strictly_before_time():
    got = category_at(HIST, [1, 1, 1, 1, 2, 3, 4], [50, 100, 101, 250, 151, 300, 999])
    # t=100 dan 200 tepat pada catatan: belum terlihat (< at)
    assert got.tolist() == [NO_CATEGORY, NO_CATEGORY, 10, 11, 20, NO_CATEGORY, NO_CATEGORY]


def test_future_records_do_not_change_result():
    items, at = np.array([1, 2, 3]), np.array([150, 160, 400])
    before = category_at(HIST, items, at)
    # catatan baru pada atau sesudah waktu paling awal tiap item yang diminta (item 1: 150)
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
