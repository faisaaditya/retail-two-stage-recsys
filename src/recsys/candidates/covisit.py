"""E06 dan E07: kandidat co-visitation (item yang dilihat bersama dalam satu sesi).

Tabel co-visitation dibangun sekali dari event semua visitor **sebelum jendela evaluasi**
(validation: train bersih; test: train bersih + val bersih), jadi tidak ada event pada atau
sesudah pred_ts yang dipakai. Sesi dipisah dengan jeda yang sama dengan harness
(`session_gap_minutes`).

Untuk tiap sesi: item unik, bobot item = bobot event tertinggi item itu di sesi
(`weights`), dan hanya `max_session_items` item terakhir yang dipakai. Setiap pasangan
(a, b) dengan a != b di sesi yang sama menambah skor(a -> b) sebesar bobot b. Dengan
`normalize=True`, skor dibagi sqrt(sesi(a) * sesi(b)) (cosine), supaya item yang sangat
populer tidak selalu menang. Untuk tiap item a disimpan `top_m` tetangga terbaik.

Rekomendasi untuk pembeli: seed = `n_seeds` item unik terbaru di history-nya (seed ke-r
berbobot 1/r); skor(b) = jumlah bobot seed x skor(seed -> b). Pembeli tanpa history
tidak punya seed, jadi hasilnya sama dengan isian.

Cara menggabungkan dengan daftar echo E05 (`echo`):
  "none"        E06: co-visitation, lalu isian
  "first"       echo E05 dulu (addtocart, lalu view), lalu co-visitation, lalu isian
  "interleave"  echo dan co-visitation bergantian (echo dulu), lalu isian
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import chain, zip_longest

import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender, _latest_first, _to_frame, _top_k, echo_lists

ECHO_MODES = ("none", "first", "interleave")


def sessionize(events: pd.DataFrame, gap_minutes: int) -> pd.Series:
    """Nomor sesi per baris `events` (urutan indeks asli): sesi baru bila jeda > gap_minutes."""
    ev = events.sort_values(["visitorid", "timestamp"], kind="stable")
    new = ev.groupby("visitorid")["timestamp"].diff().isna() | (ev["timestamp"].diff() > gap_minutes * 60_000)
    return new.cumsum().reindex(events.index).rename("session")


def build_covisitation(
    events: pd.DataFrame,
    gap_minutes: int,
    weights: dict[str, float],
    normalize: bool,
    max_session_items: int,
    top_m: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """item a -> (tetangga b, skor) terurut menurun, paling banyak top_m tetangga."""
    ev = events[["visitorid", "itemid", "timestamp"]].copy()
    ev["w"] = events["event"].astype(str).map(weights).fillna(0.0).to_numpy()
    ev["session"] = sessionize(events, gap_minutes)
    per_item = (ev.groupby(["session", "itemid"], sort=False)
                .agg(w=("w", "max"), last=("timestamp", "max")).reset_index())
    per_item = per_item.sort_values(["session", "last"], ascending=[True, False], kind="stable")
    per_item = per_item[per_item.groupby("session").cumcount() < max_session_items]
    per_item = per_item[per_item.groupby("session")["itemid"].transform("size") >= 2]

    pairs = per_item[["session", "itemid"]].merge(per_item[["session", "itemid", "w"]], on="session", suffixes=("_a", "_b"))
    pairs = pairs[pairs["itemid_a"] != pairs["itemid_b"]]
    score = pairs.groupby(["itemid_a", "itemid_b"], sort=False)["w"].sum().rename("score").reset_index()
    if normalize:
        n_sessions = per_item.groupby("itemid").size()
        score["score"] /= np.sqrt(score["itemid_a"].map(n_sessions) * score["itemid_b"].map(n_sessions))
    score = score[score["score"] > 0].sort_values(["itemid_a", "score", "itemid_b"], ascending=[True, False, True])
    score = score[score.groupby("itemid_a").cumcount() < top_m]
    return {a: (g["itemid_b"].to_numpy(), g["score"].to_numpy()) for a, g in score.groupby("itemid_a", sort=False)}


def covisit_scores(history: pd.DataFrame, table: dict, n_seeds: int) -> dict[int, dict[int, list[float]]]:
    """Per visitor di history: item -> [skor, skor mentah maksimum, jumlah seed, peringkat seed terbaik].

    skor = jumlah (skor mentah seed -> item) / peringkat seed; dipakai untuk mengurutkan co-visitation.
    """
    h = _latest_first(history).drop_duplicates(["visitorid", "itemid"])
    out = {}
    for v, g in h.groupby("visitorid", sort=False):
        scores: dict[int, list[float]] = {}
        for rank, seed in enumerate(g["itemid"].tolist()[:n_seeds], start=1):
            if seed in table:
                for b, s in zip(*table[seed]):
                    st = scores.get(int(b))
                    if st is None:
                        scores[int(b)] = [s / rank, s, 1, rank]
                    else:
                        st[0] += s / rank
                        st[1] = max(st[1], s)
                        st[2] += 1
        out[v] = scores
    return out


def covisit_lists(history: pd.DataFrame, table: dict, n_seeds: int) -> dict[int, list[int]]:
    """Per visitor di history: item hasil co-visitation, skor tertinggi dulu (seri: itemid kecil)."""
    return {v: [b for b, _ in sorted(sc.items(), key=lambda x: (-x[1][0], x[0]))]
            for v, sc in covisit_scores(history, table, n_seeds).items()}


def covisit_model(
    table: dict, n_seeds: int, echo: str, fill: Recommender, popularity: Sequence[int]
) -> Recommender:
    """E06 (`echo="none"`) atau E07 (`"first"` / `"interleave"`); sisa slot diisi `fill`, lalu `popularity`."""
    if echo not in ECHO_MODES:
        raise ValueError(f"echo harus salah satu dari {ECHO_MODES}, dapat {echo!r}")
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        cov = covisit_lists(history, table, n_seeds)
        ech = echo_lists(history) if echo != "none" else {}
        f = fill(requests, history, 2 * k).sort_values(["visitorid", "rank"])
        extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
        lists = {}
        for v in requests["visitorid"]:
            c, e = cov.get(v, []), ech.get(v, [])
            if echo == "interleave":
                head = [x for x in chain.from_iterable(zip_longest(e, c)) if x is not None]
            else:
                head = [*e, *c]
            lists[v] = _top_k(head, [*extra.get(v, []), *ranking], k)
        return _to_frame(lists)

    return recommend
