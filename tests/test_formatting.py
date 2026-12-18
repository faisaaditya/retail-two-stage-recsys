"""Tests for recsys.formatting."""
from recsys.formatting import fmt


def test_fmt_uses_decimal_point_and_four_decimals():
    assert fmt(0.27094) == "0.2709"
    assert fmt(-0.0043) == "-0.0043"
    assert fmt(1) == "1.0000"
