"""Tests for the pure functions of scripts/load_test.py: percentile, visitor mix, summary."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from load_test import percentile, summarize, visitor_mix  # noqa: E402


def test_percentile_nearest_rank():
    v = list(range(1, 101))  # 1..100
    assert percentile(v, 50) == 50 and percentile(v, 95) == 95 and percentile(v, 100) == 100
    assert percentile([3.0, 1.0, 2.0], 50) == 2.0  # does not depend on input order
    assert percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 0)


def test_visitor_mix_share_and_determinism():
    known = [10, 20, 30]
    a = visitor_mix(known, 10, 0.3, seed=1, unknown_start=1000)
    assert a == visitor_mix(known, 10, 0.3, seed=1, unknown_start=1000)
    assert len(a) == 10
    assert sorted(x for x in a if x >= 1000) == [1000, 1001, 1002]
    assert all(x in known for x in a if x < 1000)
    assert visitor_mix([], 4, 1.0, seed=0, unknown_start=5) and len(visitor_mix([], 4, 1.0, 0, 5)) == 4
    with pytest.raises(ValueError):
        visitor_mix([], 4, 0.5, seed=0, unknown_start=5)


def test_summarize():
    s = summarize([1.0, 2.0, 3.0, 4.0], errors=1, wall_s=2.0)
    assert s["n"] == 4 and s["errors"] == 1 and s["rps"] == 2.0
    assert (s["p50"], s["p95"], s["max"]) == (2.0, 4.0, 4.0)
