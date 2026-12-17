"""Bootstrap berpasangan per pembeli (docs/DESIGN.md, Significance; keputusan 2026-12-17).

Selisih metrik dihitung per pembeli (model - pembanding, pembeli yang sama), lalu pembeli
diambil ulang dengan pengembalian `samples` kali. Jumlah sampel dan seed dari configs/eval.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.config import read_simple_yaml
from recsys.evaluation.harness import EVAL_CONFIG


@dataclass(frozen=True)
class BootstrapResult:
    mean: float
    low: float
    high: float
    wins: int
    losses: int
    n: int


def load_bootstrap_settings(path=EVAL_CONFIG) -> tuple[int, int]:
    cfg = read_simple_yaml(path)
    for key in ("bootstrap_samples", "bootstrap_seed"):
        if key not in cfg:
            raise KeyError(f"{key} tidak ada di {path}")
    if cfg["bootstrap_samples"] < 1:
        raise ValueError("bootstrap_samples harus >= 1")
    return cfg["bootstrap_samples"], cfg["bootstrap_seed"]


def paired_bootstrap(
    model: pd.Series, reference: pd.Series, samples: int | None = None, seed: int | None = None, level: float = 0.95
) -> BootstrapResult:
    """`model` dan `reference` = metrik per pembeli, berindeks visitorid, berisi pembeli yang sama."""
    if set(model.index) != set(reference.index):
        raise ValueError("model dan pembanding harus berisi pembeli yang sama")
    if samples is None or seed is None:
        default_samples, default_seed = load_bootstrap_settings()
        samples = default_samples if samples is None else samples
        seed = default_seed if seed is None else seed
    d = (model - reference.reindex(model.index)).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(samples, len(d)))].mean(axis=1)
    tail = (1 - level) / 2
    return BootstrapResult(
        mean=float(d.mean()),
        low=float(np.quantile(means, tail)),
        high=float(np.quantile(means, 1 - tail)),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        n=len(d),
    )
