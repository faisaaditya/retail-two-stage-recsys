"""Dashboard (recsys.dashboard): the parsers find every number in the docs, fail when one is missing,
and the page is self-contained."""
import re

import pytest

from recsys.config import ROOT
from recsys.dashboard import (
    DashboardData,
    LatencyNumbers,
    SegmentRow,
    SourceError,
    cross_check,
    parse_experiments,
    parse_latency,
    render_dashboard,
    status_line,
)

EXPERIMENTS = (ROOT / "docs" / "experiments.md").read_text(encoding="utf-8")
LATENCY = (ROOT / "docs" / "latency.md").read_text(encoding="utf-8")


def test_experiments_md_has_every_dashboard_number():
    e = parse_experiments(EXPERIMENTS)
    assert set(e.recall) == set(e.ndcg) == {"E00", "E01", "E04", "E05", "E06", "E07-first", "E08"}
    assert all(0 <= v <= 1 for v in [*e.recall.values(), *e.ndcg.values(), *e.segment_recall.values()])
    assert len(e.segment_recall) == 4
    assert 0 < e.e07_recall_at_200 <= 1 and 0 < e.ceiling_base < e.ceiling < 1
    for diff, low, high in e.bootstrap.values():
        assert low <= diff <= high


def test_latency_md_has_every_dashboard_number():
    lat = parse_latency(LATENCY)
    assert set(lat.p95) == {"E07-first", "rerank=true"}
    assert all(0 < lo <= hi for lo, hi in lat.p95.values())
    assert lat.startup_s > 0 and 0 < lat.rss_gb[0] <= lat.rss_gb[1] and lat.rss_peak_mb > 0
    assert lat.e08_request_ms > 0


@pytest.mark.parametrize("line", [
    "| E04 | all | 1,057 | 0.0362 |",  # a baseline row (table with Recall@10)
    "| E08 | all | recall@10 | 0.0043 |",  # a bootstrap row
])
def test_missing_experiment_value_fails(line):
    text = "\n".join(row for row in EXPERIMENTS.split("\n") if not row.startswith(line))
    assert text != EXPERIMENTS
    with pytest.raises(SourceError):
        parse_experiments(text)


def test_missing_upper_bound_fails():
    with pytest.raises(SourceError):
        parse_experiments(EXPERIMENTS.replace("Upper bound of one shared list", "Bound of one list"))


def test_conflicting_values_fail():
    with pytest.raises(SourceError, match="different values"):
        parse_experiments(EXPERIMENTS.replace("| E06 | all | 1,057 | 0.0716 |", "| E06 | all | 1,057 | 0.0717 |", 1)
                          + "\n\n| Run | Segment | Buyers | Recall@10 | NDCG@10 |\n|---|---|---|---|---|\n"
                          "| E06 | all | 1,057 | 0.0716 | 0.0441 |\n")


@pytest.mark.parametrize("old", ["| E07-first | 8 |", "| Startup |", "Reference figures after A + B", "| all stages |"])
def test_missing_latency_value_fails(old):
    assert old in LATENCY
    with pytest.raises(SourceError):
        parse_latency(LATENCY.replace(old, "| removed |"))


def test_cross_check_lists_mismatches():
    assert cross_check({"a": 0.27724}, {"a": 0.2772}) == []
    problems = cross_check({"a": 0.2773, "b": 0.1}, {"a": 0.2772})
    assert len(problems) == 2 and "documented 0.2772" in problems[0] and "not in the documents" in problems[1]


def test_status_line():
    assert status_line(0.0067, 0.0025, 0.0110) == ("sig", "↑ significant gain (+0.0067, 95% CI [+0.0025, +0.0110])")
    assert status_line(0.0043, -0.0006, 0.0097)[0] == "ns"


def test_render_is_self_contained():
    lat = LatencyNumbers({"E07-first": (59.0, 75.0), "rerank=true": (548.0, 577.0)}, 8, 19.0, (1.32, 1.41), 1458.0,
                         40.7, True)
    data = DashboardData(
        subtitle="sub", provenance="prov", recall=(0.27, 0.28), ndcg=(0.24, 0.25), hit_rate=(0.31, 0.313),
        n_buyers=10, bootstrap={"recall@10": (0.01, -0.01, 0.02), "ndcg@10": (0.01, 0.005, 0.02)},
        recall_bands=[("a", 0.03), ("b", 0.26)], ndcg_bands=[("c", 0.02)],
        segments=[SegmentRow("all", 10, 0.3, 0.31, 0.27, 0.28), SegmentRow("without history", 6, 0.05, None, 0.03)],
        no_history_note="note", latency=lat, candidate_n=200,
        ladder=[("x", 0.001), ("main", 0.27)], recall_at_200=0.35, card_html="<p>card</p>", card_title="One buyer",
    )
    page = render_dashboard(data)
    assert page.startswith("<!DOCTYPE html>") and page.endswith("</html>")
    assert "<script" not in page.lower() and not re.search(r"(src|href)=\"https?://", page)
    assert page.count("<svg") == 5  # three bullet graphs, latency, ladder
    assert "✗ misses target" in page and "not applied" in page and "max-width:720px" in page
