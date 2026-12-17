"""Metrik per pembeli: Recall@K (keputusan D2) dan NDCG@K (relevansi biner, diskon log2).

Keduanya menerima daftar rekomendasi berurutan (posisi 1 = terbaik) dan himpunan
item relevan (item unik yang dibeli). Rata-rata per pembeli dihitung di harness.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Sequence


def _top_k(recommended: Sequence[int], k: int) -> Sequence[int]:
    if k < 1:
        raise ValueError(f"k harus >= 1, dapat {k}")
    top = recommended[:k]
    if len(set(top)) != len(top):
        raise ValueError("daftar rekomendasi berisi item ganda")
    return top


def recall_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Item relevan yang muncul di top-K dibagi jumlah item relevan (bukan min(K, ...), D2)."""
    if not relevant:
        raise ValueError("pembeli tanpa item relevan tidak bisa dinilai")
    rel = set(relevant)
    return sum(item in rel for item in _top_k(recommended, k)) / len(rel)


def ndcg_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """DCG top-K (gain 1 untuk item relevan, posisi i didiskon 1/log2(i+1)) dibagi DCG ideal.

    DCG ideal = semua posisi awal terisi item relevan, sebanyak min(K, jumlah item relevan).
    """
    if not relevant:
        raise ValueError("pembeli tanpa item relevan tidak bisa dinilai")
    rel = set(relevant)
    dcg = sum(1 / math.log2(i + 2) for i, item in enumerate(_top_k(recommended, k)) if item in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / idcg
