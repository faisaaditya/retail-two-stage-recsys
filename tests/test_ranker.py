"""Tests for the E08 ranker module: labels, group filter, score order, and a small LambdaRank training."""
import numpy as np
import pandas as pd

from recsys.features.build import FEATURES
from recsys.ranker.lgbm import add_labels, keep_groups_with_positive, rank_frame, train_ranker


def frame(rows):
    """rows: (visitorid, itemid, src_pos, value of the first feature); other features 0."""
    df = pd.DataFrame(rows, columns=["visitorid", "itemid", "src_pos", FEATURES[0]])
    df["pred_ts"] = 0
    for f in FEATURES[1:]:
        df[f] = 0.0
    df["src_pos"] = df["src_pos"].astype(float)
    return df


TARGETS = pd.DataFrame({"visitorid": [1, 2], "relevant": [frozenset({11}), frozenset({99})]})


def test_labels_and_groups_without_positive_dropped():
    lab = add_labels(frame([(1, 10, 1, 0), (1, 11, 2, 1), (2, 20, 1, 0), (2, 21, 2, 0)]), TARGETS)
    assert lab["label"].tolist() == [0, 1, 0, 0]
    assert keep_groups_with_positive(lab)["visitorid"].unique().tolist() == [1]


class Const:
    best_iteration = 0

    def __init__(self, scores):
        self.scores = scores

    def predict(self, x, num_iteration=None):
        return np.asarray(self.scores, dtype=float)


def test_rank_frame_orders_by_score_then_candidate_position():
    f = frame([(1, 10, 1, 0), (1, 11, 2, 0), (1, 12, 3, 0), (2, 20, 1, 0)])
    out = rank_frame(f, Const([0.1, 0.5, 0.5, 0.0]), k=2)
    assert out[out["visitorid"] == 1]["itemid"].tolist() == [11, 12]  # tie at 0.5: smaller E07-first position first
    assert out[out["visitorid"] == 2]["rank"].tolist() == [1]


def test_lambdarank_learns_signal():
    rng = np.random.default_rng(0)
    rows, rel = [], {}
    for v in range(60):
        good = int(rng.integers(0, 20))
        rel[v] = frozenset({good})
        for i in range(20):
            rows.append((v, i, i + 1, 1.0 if i == good else rng.normal() * 0.1))
    lab = add_labels(frame(rows), pd.DataFrame({"visitorid": list(rel), "relevant": list(rel.values())}))
    params = {"objective": "lambdarank", "min_data_in_leaf": 5, "verbose": -1, "deterministic": True,
              "force_row_wise": True, "seed": 42}
    b = train_ranker([lab], params, 20)
    top = rank_frame(lab, b, k=1)
    assert all(int(i) in rel[v] for v, i in zip(top["visitorid"], top["itemid"], strict=False))


def test_history_only_keeps_e07_order_without_history():
    f = frame([(1, 10, 1, 0), (1, 11, 2, 0), (2, 20, 1, 0), (2, 21, 2, 0)])
    f["u_has_history"] = [1.0, 1.0, 0.0, 0.0]
    out = rank_frame(f, Const([0.1, 0.9, 0.1, 0.9]), k=2, history_only=True)
    assert out[out["visitorid"] == 1]["itemid"].tolist() == [11, 10]  # ranker is used
    assert out[out["visitorid"] == 2]["itemid"].tolist() == [20, 21]  # E07-first order
    lab = f.assign(label=[0, 1, 0, 1])
    assert keep_groups_with_positive(lab, history_only=True)["visitorid"].unique().tolist() == [1]
