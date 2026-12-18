"""Read the config files in configs/ (simple `key: value` format, no YAML library)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def _number(text: str) -> int | float:
    try:
        return int(text)
    except ValueError:
        return float(text)


def read_simple_yaml(path: Path) -> dict[str, int | float]:
    """Read `key: value` lines holding numbers (integers, or decimals with a point); `#` comments are ignored.

    A missing file gives an empty dict, so that the caller can use default values.
    """
    out: dict[str, int | float] = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = _number(v.strip())
    return out
