"""Harness evaluasi offline: satu prediksi per pembeli, history hanya sebelum waktu prediksi.

Aturan (docs/DESIGN.md, Evaluation standard; PRD.md D1 sampai D3):

- Pembeli = visitor dengan minimal satu `transaction` di jendela evaluasi.
- Waktu prediksi (`cutoff`):
  - "session" (utama): awal sesi yang berisi pembelian pertama pembeli itu di
    jendela evaluasi. Sesi baru dimulai bila jeda antar event visitor lebih dari
    `session_gap_minutes` (configs/eval.yaml). Pertanyaannya: apa yang dibeli di kunjungan ini.
  - "purchase" (pembanding): timestamp pembelian pertama itu sendiri.
- Item relevan = semua item unik yang ia beli di jendela evaluasi (D2).
- Model hanya menerima event milik pembeli itu sendiri yang terjadi sebelum waktu
  prediksi (D1), dari semua jendela yang diberikan pemanggil. Label tidak pernah
  dikirim ke model. Data lain (misalnya popularitas) disiapkan pemanggil dari
  train atau train + val, di luar harness.
- Segmen: semua pembeli, pembeli baru dan kembali (kembali = punya event di
  `prior`, biasanya train + val mentah), dan laporan tambahan D3 tanpa visitor
  berat (> max_events event di jendela evaluasi itu sendiri). Juga pembeli
  tanpa history dan dengan history: tanpa history = tidak ada satu pun event
  yang dikirim ke model (event sebelum waktu prediksi di `history`); dengan
  cutoff "session" artinya tanpa event sebelum sesi pembelian.

Model adalah fungsi `recommend(requests, history, k)`:
  requests  DataFrame [visitorid, pred_ts] (pred_ts = timestamp ms)
  history   DataFrame event (kolom sama dengan load_events) yang sudah difilter
  hasil     DataFrame [visitorid, itemid, rank], rank 1 = terbaik
"""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from recsys.config import CONFIG_DIR, read_simple_yaml
from recsys.data.clean import load_max_events
from recsys.evaluation.metrics import average_precision_at_k, ndcg_at_k, recall_at_k

Recommender = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]
EVAL_CONFIG = CONFIG_DIR / "eval.yaml"
CUTOFFS = ("session", "purchase")


def _load_eval_int(name: str, path, low: int, high: int | None = None) -> int:
    """Baca satu bilangan bulat dari configs/eval.yaml; tidak ada nilai default di kode."""
    cfg = read_simple_yaml(path)
    if name not in cfg:
        raise KeyError(f"{name} tidak ada di {path}")
    value = cfg[name]
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} harus di [{low}, {high if high is not None else 'tak hingga'}], dapat {value}")
    return value


def load_session_gap_minutes(path=EVAL_CONFIG) -> int:
    """Jeda pemisah sesi dalam menit."""
    return _load_eval_int("session_gap_minutes", path, 1)


def load_long_tail_head_percent(path=EVAL_CONFIG) -> int:
    """Persen pembelian train yang dicakup item head (untuk long-tail share)."""
    return _load_eval_int("long_tail_head_percent", path, 1, 100)


def load_candidate_n(path=EVAL_CONFIG) -> int:
    """Panjang daftar untuk candidate recall@N (AC6)."""
    return _load_eval_int("candidate_n", path, 1)


def session_start(events: pd.DataFrame, at: pd.Series, gap_minutes: int) -> pd.Series:
    """Awal sesi yang berisi timestamp `at[visitorid]` untuk tiap visitor di `at`.

    Sesi = rangkaian event satu visitor dengan jeda <= gap_minutes. Event visitor
    lain dan event sesudah `at` tidak memengaruhi hasil.
    """
    gap_ms = gap_minutes * 60_000
    ts = events.loc[events["visitorid"].isin(at.index), ["visitorid", "timestamp"]]
    ts = ts.join(at.rename("at"), on="visitorid")
    ts = ts[ts["timestamp"] <= ts["at"]].drop_duplicates().sort_values(["visitorid", "timestamp"])
    new_session = ts.groupby("visitorid")["timestamp"].diff().isna() | (ts["timestamp"].diff() > gap_ms)
    starts = ts.loc[new_session]
    return starts.groupby("visitorid")["timestamp"].max().reindex(at.index).rename("session_start")


def _is_tx(events: pd.DataFrame) -> pd.Series:
    return events["event"].astype(str) == "transaction"


def make_targets(
    window: pd.DataFrame,
    history: pd.DataFrame | None = None,
    cutoff: str = "session",
    gap_minutes: int | None = None,
) -> pd.DataFrame:
    """Satu baris per pembeli: visitorid, first_purchase_ts, pred_ts, relevant (frozenset item unik).

    Untuk cutoff "session", sesi dihitung dari event pembeli di `history` dan `window`
    (sesi bisa mulai sebelum jendela evaluasi). `gap_minutes` default dari configs/eval.yaml.
    """
    if cutoff not in CUTOFFS:
        raise ValueError(f"cutoff harus salah satu dari {CUTOFFS}, dapat {cutoff!r}")
    tx = window[_is_tx(window)]
    if tx.empty:
        raise ValueError("jendela evaluasi tidak berisi transaction")
    grouped = tx.groupby("visitorid")
    first = grouped["timestamp"].min()
    if cutoff == "purchase":
        pred = first
    else:
        if gap_minutes is None:
            gap_minutes = load_session_gap_minutes()
        frames = [window] if history is None else [history, window]
        pred = session_start(pd.concat([f[["visitorid", "timestamp"]] for f in frames]), first, gap_minutes)
    return pd.DataFrame({
        "first_purchase_ts": first,
        "pred_ts": pred,
        "relevant": grouped["itemid"].agg(frozenset),
    }).reset_index()


def history_before(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Event pembeli target dengan timestamp < pred_ts miliknya; event visitor lain dibuang."""
    merged = history.merge(targets[["visitorid", "pred_ts"]], on="visitorid", how="inner")
    keep = merged["timestamp"] < merged["pred_ts"]
    return merged.loc[keep, history.columns].sort_values("timestamp", kind="stable").reset_index(drop=True)


def _check_recs(recs: pd.DataFrame, targets: pd.DataFrame, k: int) -> pd.DataFrame:
    missing = {"visitorid", "itemid", "rank"} - set(recs.columns)
    if missing:
        raise ValueError(f"hasil rekomendasi tidak punya kolom {sorted(missing)}")
    unknown = set(recs["visitorid"]) - set(targets["visitorid"])
    if unknown:
        raise ValueError(f"rekomendasi untuk {len(unknown)} visitor yang tidak diminta")
    top = recs.sort_values(["visitorid", "rank"], kind="stable").groupby("visitorid").head(k)
    if top.duplicated(["visitorid", "itemid"]).any():
        raise ValueError("ada item ganda di top-K satu visitor")
    return top


def score(recs: pd.DataFrame, targets: pd.DataFrame, k: int) -> pd.DataFrame:
    """Nilai per pembeli, plus kolom `recommended` (tuple top-K) untuk metrik atas seluruh daftar.

    Pembeli tanpa rekomendasi mendapat 0.
    """
    top = _check_recs(recs, targets, k)
    lists = top.groupby("visitorid")["itemid"].agg(list)
    rows = []
    for v, rel in zip(targets["visitorid"], targets["relevant"]):
        rec = lists.get(v, [])
        rows.append({
            "visitorid": v,
            "n_relevant": len(rel),
            "n_recommended": len(rec),
            f"recall@{k}": recall_at_k(rec, rel, k),
            f"ndcg@{k}": ndcg_at_k(rec, rel, k),
            f"map@{k}": average_precision_at_k(rec, rel, k),
            "recommended": tuple(rec),
        })
    return pd.DataFrame(rows)


def add_segments(
    per_buyer: pd.DataFrame,
    window: pd.DataFrame,
    prior: pd.DataFrame,
    max_events: int,
    model_history: pd.DataFrame,
) -> pd.DataFrame:
    """Tambah kolom segmen.

    returning    ada event di `prior`
    heavy        > max_events event di jendela evaluasi
    has_history  ada event di `model_history` (history yang dikirim ke model, sudah dipotong di waktu prediksi)
    """
    counts = window.groupby("visitorid").size()
    out = per_buyer.copy()
    out["returning"] = out["visitorid"].isin(prior["visitorid"].unique())
    out["heavy"] = out["visitorid"].map(counts).fillna(0).gt(max_events)
    out["has_history"] = out["visitorid"].isin(model_history["visitorid"].unique())
    return out


def segments(per_buyer: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Potongan per_buyer untuk tiap segmen laporan."""
    return {
        "semua": per_buyer,
        "baru": per_buyer[~per_buyer["returning"]],
        "kembali": per_buyer[per_buyer["returning"]],
        "semua tanpa berat (D3)": per_buyer[~per_buyer["heavy"]],
        "tanpa history": per_buyer[~per_buyer["has_history"]],
        "dengan history": per_buyer[per_buyer["has_history"]],
    }


def summarize(per_buyer: pd.DataFrame, k: int) -> pd.DataFrame:
    """Rata-rata per pembeli untuk tiap segmen (Recall@K, NDCG@K, MAP@K)."""
    rows = []
    for name, part in segments(per_buyer).items():
        rows.append({
            "segmen": name,
            "pembeli": len(part),
            f"recall@{k}": part[f"recall@{k}"].mean(),
            f"ndcg@{k}": part[f"ndcg@{k}"].mean(),
            f"map@{k}": part[f"map@{k}"].mean(),
            "tanpa rekomendasi": int((part["n_recommended"] == 0).sum()),
        })
    return pd.DataFrame(rows).set_index("segmen")


def evaluate(
    recommend: Recommender,
    window: pd.DataFrame,
    history: pd.DataFrame,
    prior: pd.DataFrame,
    k: int = 10,
    max_events: int | None = None,
    cutoff: str = "session",
    gap_minutes: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jalankan model pada semua pembeli di `window`; kembalikan (nilai per pembeli, ringkasan per segmen).

    window      event jendela evaluasi (val atau test), tidak dibersihkan untuk test (D3)
    history     semua event yang boleh dilihat model (mis. train + val bersih + test); difilter per pembeli
    prior       event sebelum jendela evaluasi, untuk segmen baru/kembali (biasanya train + val mentah)
    max_events  ambang visitor berat; default dari configs/clean.yaml
    cutoff      "session" (utama) atau "purchase" (pembanding); lihat docstring modul
    gap_minutes jeda pemisah sesi; default dari configs/eval.yaml
    """
    if max_events is None:
        max_events = load_max_events()
    targets = make_targets(window, history, cutoff, gap_minutes)
    requests = targets[["visitorid", "pred_ts"]].copy()
    model_history = history_before(history, targets)
    recs = recommend(requests, model_history, k)
    per_buyer = add_segments(score(recs, targets, k), window, prior, max_events, model_history)
    return per_buyer, summarize(per_buyer, k)
