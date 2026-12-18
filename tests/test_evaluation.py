"""Tests for metrics and the harness on small synthetic data; expected values are computed by hand in comments."""
import math

import pandas as pd
import pytest

from recsys.evaluation.harness import (
    evaluate,
    history_before,
    load_session_gap_minutes,
    make_targets,
    score,
    session_start,
)
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k


def events(rows: list[tuple[int, str, int, int]]) -> pd.DataFrame:
    """rows = [(visitorid, event, itemid, timestamp)], same shape as load_events."""
    df = pd.DataFrame(rows, columns=["visitorid", "event", "itemid", "timestamp"])
    df["event"] = df["event"].astype("category")
    df["transactionid"] = pd.array([1.0 if e == "transaction" else None for e in df["event"]], dtype="Float64")
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def recs(rows: dict[int, list[int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(v, item, r) for v, items in rows.items() for r, item in enumerate(items, start=1)],
        columns=["visitorid", "itemid", "rank"],
    )


# --- metrik


def test_recall_counts_hits_in_top_k():
    # relevant {1, 2}; top-2 = [1, 9] -> 1 hit of 2 = 0.5; top-3 = [1, 9, 2] -> 2 of 2 = 1
    assert recall_at_k([1, 9, 2], {1, 2}, k=2) == 0.5
    assert recall_at_k([1, 9, 2], {1, 2}, k=3) == 1.0


def test_recall_denominator_is_all_unique_bought_items():
    # D2: 12 items bought, all 10 of the top-10 hit -> 10/12, not 10/min(10, 12) = 1
    assert recall_at_k(list(range(10)), set(range(12)), k=10) == pytest.approx(10 / 12)


def test_ndcg_hand_computed():
    # relevant {1, 2}, list [9, 1, 2]:
    # DCG = 1/log2(3) + 1/log2(4) = 0.6309 + 0.5 = 1.1309; IDCG = 1 + 1/log2(3) = 1.6309; NDCG = 0.6934
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([9, 1, 2], {1, 2}, k=3) == pytest.approx(expected)
    assert ndcg_at_k([9, 1, 2], {1, 2}, k=3) == pytest.approx(0.6934, abs=1e-4)


def test_ndcg_ideal_uses_at_most_k_positions():
    # 3 relevant items, k = 2, both top positions hit -> DCG = IDCG -> 1
    assert ndcg_at_k([1, 2], {1, 2, 3}, k=2) == 1.0
    assert ndcg_at_k([], {1}, k=10) == 0.0


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        recall_at_k([1, 1], {1}, k=2)  # item ganda
    with pytest.raises(ValueError):
        ndcg_at_k([1], set(), k=1)  # no relevant items
    with pytest.raises(ValueError):
        recall_at_k([1], {1}, k=0)


# --- harness, "purchase" cutoff (reference): timestamps in milliseconds, all in one session

# Train/val: visitor 1 views item 5 (t=1). Visitor 3 is only in train (not a test buyer).
PRIOR = events([(1, "view", 5, 1), (3, "view", 6, 2)])
# Test: visitor 1 views 7 (t=10), buys 7 (t=12), views 9 (t=13), buys 8 (t=15), buys 7 again (t=16).
#       visitor 2 (new) buys 4 (t=20), with 3 views before and 2 views after.
WINDOW = events(
    [(1, "view", 7, 10), (1, "transaction", 7, 12), (1, "view", 9, 13), (1, "transaction", 8, 15),
     (1, "transaction", 7, 16)]
    + [(2, "view", 4, t) for t in (17, 18, 19)] + [(2, "transaction", 4, 20)]
    + [(2, "view", 3, t) for t in (21, 22)]
)
HISTORY = pd.concat([PRIOR, WINDOW], ignore_index=True)


def test_targets_first_purchase_and_unique_items():
    t = make_targets(WINDOW, cutoff="purchase").set_index("visitorid")
    assert t.loc[1, "pred_ts"] == 12 and t.loc[1, "relevant"] == {7, 8}
    assert t.loc[2, "pred_ts"] == 20 and t.loc[2, "relevant"] == {4}
    assert 3 not in t.index


def test_history_is_own_events_strictly_before_prediction():
    h = history_before(HISTORY, make_targets(WINDOW, cutoff="purchase"))
    # visitor 1: t=1 (train) and t=10 (test session); t=12 (purchase time) and later are not
    assert h.loc[h["visitorid"] == 1, "timestamp"].tolist() == [1, 10]
    assert h.loc[h["visitorid"] == 2, "timestamp"].tolist() == [17, 18, 19]
    assert 3 not in set(h["visitorid"])  # not a buyer, not sent


def test_model_never_sees_labels_or_future():
    seen = {}

    def spy(requests, history, k):
        seen["requests"], seen["history"] = requests, history
        return recs({})

    evaluate(spy, WINDOW, HISTORY, PRIOR, k=10, max_events=3, cutoff="purchase")
    assert list(seen["requests"].columns) == ["visitorid", "pred_ts"]
    merged = seen["history"].merge(seen["requests"], on="visitorid")
    assert len(merged) == len(seen["history"])  # only the requested buyers
    assert (merged["timestamp"] < merged["pred_ts"]).all()


def test_evaluate_hand_computed():
    # visitor 1: relevant {7, 8}, list [7, 5] -> recall 1/2; NDCG = 1 / (1 + 1/log2(3)) = 0.6131
    # visitor 2: relevant {4},    list [9, 4] -> recall 1;   NDCG = (1/log2(3)) / 1 = 0.6309
    def fixed(requests, history, k):
        return recs({1: [7, 5], 2: [9, 4]})

    per_buyer, summary = evaluate(fixed, WINDOW, HISTORY, PRIOR, k=10, max_events=3, cutoff="purchase")
    n1 = 1 / (1 + 1 / math.log2(3))
    n2 = 1 / math.log2(3)
    assert summary.loc["semua", "recall@10"] == pytest.approx((0.5 + 1) / 2)
    assert summary.loc["semua", "ndcg@10"] == pytest.approx((n1 + n2) / 2)
    # visitor 1 is returning (in PRIOR), visitor 2 is new
    assert summary.loc["kembali", "recall@10"] == 0.5 and summary.loc["kembali", "pembeli"] == 1
    assert summary.loc["baru", "recall@10"] == 1.0 and summary.loc["baru", "pembeli"] == 1
    # D3: visitor 2 has 6 events in the test window > 3 -> left out of the extra report; visitor 1 has 5 > 3 too
    assert summary.loc["semua tanpa berat (D3)", "pembeli"] == 0
    _, summary_4 = evaluate(fixed, WINDOW, HISTORY, PRIOR, k=10, max_events=5, cutoff="purchase")
    # threshold 5: visitor 1 (5 events) kept, visitor 2 (6 events) left out
    assert summary_4.loc["semua tanpa berat (D3)", "pembeli"] == 1
    assert summary_4.loc["semua tanpa berat (D3)", "recall@10"] == 0.5


def test_heavy_counted_in_evaluation_window_only():
    # visitor 1 has many events in PRIOR, but D3 counts within the test window only
    prior = pd.concat([PRIOR, events([(1, "view", 5, t) for t in range(100, 120)])], ignore_index=True)
    _, summary = evaluate(lambda r, h, k: recs({}), WINDOW, HISTORY, prior, k=10, max_events=5, cutoff="purchase")
    assert summary.loc["semua tanpa berat (D3)", "pembeli"] == 1


def test_missing_recommendations_score_zero_and_are_counted():
    _, summary = evaluate(lambda r, h, k: recs({1: [7]}), WINDOW, HISTORY, PRIOR, k=10, max_events=99, cutoff="purchase")
    assert summary.loc["semua", "tanpa rekomendasi"] == 1
    assert summary.loc["semua", "recall@10"] == pytest.approx((0.5 + 0) / 2)


def test_score_uses_rank_not_row_order_and_cuts_at_k():
    targets = make_targets(WINDOW, cutoff="purchase")
    shuffled = pd.DataFrame({"visitorid": [2, 2, 2], "itemid": [4, 9, 8], "rank": [3, 1, 2]})
    out = score(shuffled, targets, k=2).set_index("visitorid")
    assert out.loc[2, "recall@2"] == 0.0  # item 4 is at rank 3, outside the top-2
    assert out.loc[2, "n_recommended"] == 2


def test_score_rejects_bad_output():
    targets = make_targets(WINDOW, cutoff="purchase")
    with pytest.raises(ValueError):
        score(recs({99: [1]}), targets, k=10)  # visitor that was not requested
    with pytest.raises(ValueError):
        score(recs({1: [7, 7]}), targets, k=10)  # item ganda
    with pytest.raises(ValueError):
        score(pd.DataFrame({"visitorid": [1], "itemid": [7]}), targets, k=10)  # no rank column


# --- harness, "session" cutoff (main): timestamps in minutes

MIN = 60_000


def test_repo_config_session_gap():
    assert load_session_gap_minutes() == 30


def test_session_start_hand_computed():
    # minutes 0, 10 | 100, 105, 110 (buy), 200 -> a 90-minute gap > 30 splits sessions; the purchase session starts at minute 100
    ev = events([(1, "view", 1, m * MIN) for m in (0, 10, 100, 105, 200)] + [(1, "transaction", 1, 110 * MIN)])
    start = session_start(ev, pd.Series({1: 110 * MIN}), gap_minutes=30)
    assert start.loc[1] == 100 * MIN


def test_session_gap_equal_to_threshold_does_not_split():
    # a gap of exactly 30 minutes does not split a session (what splits: > 30)
    ev = events([(1, "view", 1, 0), (1, "transaction", 1, 30 * MIN)])
    assert session_start(ev, pd.Series({1: 30 * MIN}), gap_minutes=30).loc[1] == 0
    ev = events([(1, "view", 1, 0), (1, "transaction", 1, 31 * MIN)])
    assert session_start(ev, pd.Series({1: 31 * MIN}), gap_minutes=30).loc[1] == 31 * MIN


# visitor 1: an old visit in train (minutes 0, 5), then a test session at minutes 1000-1020 with a purchase at 1010, another at 2000
# visitor 2: the session starts at the end of val (minute 990) and continues into test (purchase at 1005)
S_PRIOR = events([(1, "view", 5, 0), (1, "addtocart", 6, 5 * MIN), (2, "view", 3, 990 * MIN)])
S_WINDOW = events(
    [(1, "view", 7, 1000 * MIN), (1, "transaction", 7, 1010 * MIN), (1, "view", 8, 1020 * MIN),
     (1, "transaction", 8, 2000 * MIN), (2, "transaction", 3, 1005 * MIN)]
)
S_HISTORY = pd.concat([S_PRIOR, S_WINDOW], ignore_index=True)


def test_session_targets():
    t = make_targets(S_WINDOW, S_HISTORY, cutoff="session", gap_minutes=30).set_index("visitorid")
    assert t.loc[1, "pred_ts"] == 1000 * MIN and t.loc[1, "first_purchase_ts"] == 1010 * MIN
    assert t.loc[1, "relevant"] == {7, 8}
    assert t.loc[2, "pred_ts"] == 990 * MIN  # a session can start before the evaluation window


def test_session_cutoff_hides_whole_purchase_session():
    seen = {}

    def spy(requests, history, k):
        seen["history"] = history
        return recs({})

    evaluate(spy, S_WINDOW, S_HISTORY, S_PRIOR, k=10, max_events=99, cutoff="session", gap_minutes=30)
    h = seen["history"]
    # visitor 1 sees only the old visit (minutes 0 and 5); visitor 2 has no history before their session
    assert h.loc[h["visitorid"] == 1, "timestamp"].tolist() == [0, 5 * MIN]
    assert 2 not in set(h["visitorid"])


def test_session_vs_purchase_cutoff_hand_computed():
    def echo(requests, history, k):
        # repeat items from one's own history, latest first
        h = history.sort_values("timestamp", ascending=False).drop_duplicates(["visitorid", "itemid"])
        return recs({v: g["itemid"].tolist()[:k] for v, g in h.groupby("visitorid")})

    # purchase: visitor 1 viewed 5, 6, 7 before minute 1010 -> hits 7 of {7, 8} = 0.5; visitor 2 viewed 3 -> 1
    _, s_p = evaluate(echo, S_WINDOW, S_HISTORY, S_PRIOR, k=10, max_events=99, cutoff="purchase")
    assert s_p.loc["semua", "recall@10"] == pytest.approx(0.75)
    # session: visitor 1 has only 5, 6 -> 0; visitor 2 has no history -> 0
    _, s_s = evaluate(echo, S_WINDOW, S_HISTORY, S_PRIOR, k=10, max_events=99, cutoff="session", gap_minutes=30)
    assert s_s.loc["semua", "recall@10"] == 0.0
    assert s_s.loc["semua", "tanpa rekomendasi"] == 1


def test_bad_cutoff_rejected():
    with pytest.raises(ValueError):
        make_targets(S_WINDOW, S_HISTORY, cutoff="first")


def test_history_segments_follow_cutoff():
    # session cutoff: visitor 1 has an old visit (minutes 0, 5) -> with history; visitor 2 -> without history
    pb, s_s = evaluate(lambda r, h, k: recs({}), S_WINDOW, S_HISTORY, S_PRIOR, k=10, max_events=99,
                       cutoff="session", gap_minutes=30)
    assert pb.set_index("visitorid")["has_history"].to_dict() == {1: True, 2: False}
    assert s_s.loc["tanpa history", "pembeli"] == 1 and s_s.loc["dengan history", "pembeli"] == 1
    # purchase cutoff: visitor 2 has a view at minute 990 before buying -> both with history
    _, s_p = evaluate(lambda r, h, k: recs({}), S_WINDOW, S_HISTORY, S_PRIOR, k=10, max_events=99, cutoff="purchase")
    assert s_p.loc["tanpa history", "pembeli"] == 0 and s_p.loc["dengan history", "pembeli"] == 2


def test_history_segment_scores_hand_computed():
    # the list is [7] for every buyer:
    # visitor 1 (with history) relevant {7, 8} -> 1/2; visitor 2 (without history) relevant {3} -> 0; all = 0.25
    _, s = evaluate(lambda r, h, k: recs({v: [7] for v in r["visitorid"]}), S_WINDOW, S_HISTORY, S_PRIOR,
                    k=10, max_events=99, cutoff="session", gap_minutes=30)
    assert s.loc["dengan history", "recall@10"] == 0.5
    assert s.loc["tanpa history", "recall@10"] == 0.0
    assert s.loc["semua", "recall@10"] == 0.25


# --- extra metrics: MAP@K, coverage, long-tail share


def test_average_precision_hand_computed():
    from recsys.evaluation.metrics import average_precision_at_k as ap

    # relevant {1, 2}, list [1, 9, 2]: hits at position 1 (P = 1/1) and 3 (P = 2/3) -> (1 + 2/3) / min(3, 2) = 0.8333
    assert ap([1, 9, 2], {1, 2}, k=3) == pytest.approx((1 + 2 / 3) / 2)
    # k = 2: only position 1 hits -> 1 / min(2, 2) = 0.5
    assert ap([1, 9, 2], {1, 2}, k=2) == 0.5
    # 12 relevant items, k = 10, all 10 positions hit -> 10 / min(10, 12) = 1
    assert ap(list(range(10)), set(range(12)), k=10) == 1.0
    assert ap([], {1}, k=10) == 0.0


def test_coverage_counts_catalogue_items_only():
    from recsys.evaluation.metrics import coverage

    # lists hold 1, 2, 3, 99; catalogue {1..5}; 99 is outside the catalogue -> 3 / 5
    assert coverage([[1, 2], [2, 3, 99], []], catalogue={1, 2, 3, 4, 5}) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        coverage([[1]], catalogue=set())


def test_long_tail_share_is_mean_per_list():
    from recsys.evaluation.metrics import long_tail_share

    # head {1}: list [1, 2] -> 1/2 tail, [3, 4] -> 2/2 tail, the empty list is skipped -> (0.5 + 1) / 2 = 0.75
    assert long_tail_share([[1, 2], [3, 4], []], head={1}) == pytest.approx(0.75)
    assert math.isnan(long_tail_share([[]], head={1}))


def test_head_items_cover_share_of_popularity():
    from recsys.evaluation.metrics import head_items

    pop = pd.Series({10: 5, 20: 3, 30: 1, 40: 1, 50: 0})  # total 10
    assert head_items(pop, 0.5) == {10}  # 5/10 = 0.5 already reaches the limit
    assert head_items(pop, 0.6) == {10, 20}  # 0,5 < 0,6 -> tambah 20 (0,8)
    assert head_items(pop, 1.0) == {10, 20, 30, 40}  # items with count 0 are never head
    with pytest.raises(ValueError):
        head_items(pop, 0)


def test_evaluate_reports_map_and_recommended_lists():
    # visitor 1: relevant {7, 8}, list [5, 7] -> AP = (1/2) / 2 = 0.25; visitor 2: relevant {4}, list [4] -> 1
    def fixed(requests, history, k):
        return recs({1: [5, 7], 2: [4]})

    per_buyer, summary = evaluate(fixed, WINDOW, HISTORY, PRIOR, k=10, max_events=99, cutoff="purchase")
    assert summary.loc["semua", "map@10"] == pytest.approx((0.25 + 1) / 2)
    assert per_buyer.set_index("visitorid")["recommended"].to_dict() == {1: (5, 7), 2: (4,)}


def test_repo_config_extra_metric_settings(tmp_path):
    from recsys.evaluation.harness import load_candidate_n, load_long_tail_head_percent

    assert load_long_tail_head_percent() == 50
    assert load_candidate_n() == 200
    bad = tmp_path / "eval.yaml"
    bad.write_text("long_tail_head_percent: 120\ncandidate_n: 0\n")
    with pytest.raises(ValueError):
        load_long_tail_head_percent(bad)
    with pytest.raises(ValueError):
        load_candidate_n(bad)
    with pytest.raises(KeyError):
        load_session_gap_minutes(bad)
