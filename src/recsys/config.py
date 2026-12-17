"""Baca file config di configs/ (format `key: value` sederhana, tanpa library YAML)."""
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
    """Baca baris `key: value` berisi bilangan (bulat, atau desimal dengan titik); komentar `#` diabaikan.

    File yang tidak ada menghasilkan dict kosong, supaya pemanggil bisa memakai nilai default.
    """
    out: dict[str, int | float] = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = _number(v.strip())
    return out
