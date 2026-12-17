"""Baca file config di configs/ (format `key: value` sederhana, tanpa library YAML)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def read_simple_yaml(path: Path) -> dict[str, int]:
    """Baca baris `key: value` berisi bilangan bulat; komentar `#` diabaikan.

    File yang tidak ada menghasilkan dict kosong, supaya pemanggil bisa memakai nilai default.
    """
    out: dict[str, int] = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = int(v.strip())
    return out
