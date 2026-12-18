"""Number format for the Markdown tables that the experiment scripts print."""
from __future__ import annotations


def fmt(x: float) -> str:
    """Four decimals with a decimal point, e.g. 0.2709 or -0.0043."""
    return f"{x:.4f}"
