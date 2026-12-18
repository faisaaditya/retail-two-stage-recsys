"""Tests for the HTML demo (recsys.report): buyer selection and page content."""
import pandas as pd

from recsys.report import GROUPS, Case, render_html, select_buyers, summary_rows


def per_buyer():
    rows = []
    for v in range(60):
        hist = v % 2 == 0
        e07 = 0.5 if v % 3 == 0 else 0.0
        e08 = e07 + (0.2 if v % 5 == 0 else 0.0) - (0.1 if v % 7 == 0 and e07 > 0 else 0.0)
        rows.append({"visitorid": v, "has_history": hist, "e07_hits": int(e07 > 0), "e08_hits": int(e08 > 0),
                     "e07_ndcg": e07, "e08_ndcg": e08})
    return pd.DataFrame(rows)


def test_selection_is_fixed_by_seed_and_unique():
    a = select_buyers(per_buyer(), 2, seed=42)
    assert a == select_buyers(per_buyer(), 2, seed=42)
    ids = [v for _, v in a]
    assert len(ids) == len(set(ids))
    assert {g for g, _ in a} <= {name for name, _ in GROUPS}
    df = per_buyer().set_index("visitorid")
    for g, v in a:
        cond = dict(GROUPS)[g]
        assert bool(cond(df.reset_index()).set_axis(df.index).loc[v])


def test_selection_includes_failures():
    groups = {g for g, _ in select_buyers(per_buyer(), 1, seed=0)}
    assert "No history: missed" in groups and "With history: missed by both" in groups


def test_html_marks_hits_and_has_no_external_resources():
    hist = pd.DataFrame({"timestamp": [1_440_000_000_000], "event": ["view"], "itemid": [7]})
    case = Case("With history: hit by both", 5, 1_440_000_100_000, [7, 9], hist, [7, 3], [3, 7],
                {7: 1, 3: 2}, 0.5, 0.4)
    empty = Case("No history: missed", 6, 1_440_000_100_000, [4], hist.iloc[0:0], [1, 2], [1, 2])
    html = render_html([case, empty], "Demo <test>", "intro", headline=[("Recall@10", "0.28", "E07-first")])
    assert html.startswith("<!DOCTYPE html>") and "Demo &lt;test&gt;" in html
    assert html.count('class="hit"') == 2  # item 7 is in both lists of buyer 5
    assert "&#10003; bought" in html and "No events before this visit." in html
    assert "<script" not in html and "http" not in html
    assert "&#10003;" in html  # hits are also marked with a symbol, not only colour
    assert "E08 ranks worse" in html and "E07-first: hit 1/2" in html and "E08: hit 1/2" in html
    assert 'name="viewport"' in html  # readable on phones
    # groups can be collapsed
    assert html.count('<details class="group"') == 2 and '<details class="group" open>' in html
    assert "&darr;1" in html and "&uarr;1" in html  # item 7: 1 -> 2, item 3: 2 -> 1
    assert 'class="tag new"' in html  # item 3 is not in the history
    assert "WIB" in html and '<div class="value">0.28</div>' in html


def test_history_beyond_limit_goes_into_details():
    hist = pd.DataFrame({"timestamp": [1_440_000_000_000 - i for i in range(10)], "event": ["view"] * 10,
                         "itemid": list(range(10))})
    html = render_html([Case("No history: missed", 1, 1_440_000_100_000, list(range(20, 34)), hist, [1], [1])],
                       "t", "i")
    assert "<summary>4 older events</summary>" in html and "<summary>+9 more</summary>" in html


def test_summary_rows_count_all_buyers():
    pb = per_buyer()
    rows = {r[0]: r for r in summary_rows(pb, select_buyers(pb, 2, seed=1))}
    assert rows["All test buyers"][1] == 60 and rows["With history"][1] + rows["No history"][1] == 60
    assert rows["All test buyers"][3] == (pb["e07_hits"] > 0).mean()
