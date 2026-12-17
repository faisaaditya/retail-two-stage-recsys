"""Metrik evaluasi (docs/DESIGN.md, Evaluation standard).

Per pembeli: Recall@K (keputusan D2), NDCG@K (relevansi biner, diskon log2), AP@K (untuk MAP@K).
Atas seluruh daftar: coverage dan long-tail share; `head_items` menentukan item head.

Metrik per pembeli menerima daftar rekomendasi berurutan (posisi 1 = terbaik) dan
himpunan item relevan (item unik yang dibeli). Rata-rata per pembeli dihitung di harness.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Sequence

import pandas as pd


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


def average_precision_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """AP@K: rata-rata precision@i pada posisi i (<= K) yang berisi item relevan,
    dibagi min(K, jumlah item relevan). MAP@K = rata-rata AP@K per pembeli (di harness)."""
    if not relevant:
        raise ValueError("pembeli tanpa item relevan tidak bisa dinilai")
    rel = set(relevant)
    hits, total = 0, 0.0
    for i, item in enumerate(_top_k(recommended, k), start=1):
        if item in rel:
            hits += 1
            total += hits / i
    return total / min(k, len(rel))


# --- metrik atas seluruh daftar rekomendasi (bukan per pembeli)


def coverage(lists: Iterable[Sequence[int]], catalogue: Collection[int]) -> float:
    """Item unik di katalog yang muncul di minimal satu daftar, dibagi ukuran katalog.

    Item yang direkomendasikan tapi tidak ada di katalog tidak dihitung.
    """
    if not catalogue:
        raise ValueError("katalog kosong")
    cat = set(catalogue)
    shown = {item for items in lists for item in items}
    return len(shown & cat) / len(cat)


def long_tail_share(lists: Iterable[Sequence[int]], head: Collection[int]) -> float:
    """Rata-rata per pembeli dari porsi item di daftarnya yang bukan item head (APLT).

    Daftar kosong dilewati. Hasil NaN bila semua daftar kosong.
    """
    h = set(head)
    shares = [sum(item not in h for item in items) / len(items) for items in lists if len(items)]
    return sum(shares) / len(shares) if shares else math.nan


def head_items(popularity: pd.Series, share: float) -> set:
    """Item head: item terpopuler (urut menurun) yang bersama-sama mencakup `share` dari total popularitas.

    `popularity` = itemid -> hitungan (mis. pembeli unik di train). Item dengan hitungan 0 tidak pernah head.
    Item yang membuat jumlah kumulatif melewati batas ikut masuk head.
    """
    if not 0 < share <= 1:
        raise ValueError(f"share harus di (0, 1], dapat {share}")
    counts = popularity[popularity > 0].sort_values(ascending=False, kind="stable")
    cum = counts.cumsum() / counts.sum()
    n = int((cum < share).sum()) + 1
    return set(counts.index[:n])
