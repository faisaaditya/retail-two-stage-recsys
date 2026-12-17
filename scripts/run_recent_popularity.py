"""Uji A2: E04 (popularitas bergulir) dan E05 (E03 dengan isian E04). Lihat docs/experiments.md.

Dua langkah, supaya test hanya dijalankan sekali dengan N yang sudah dipilih:

  python scripts/run_recent_popularity.py val    grid N di validation, cetak N terpilih
  python scripts/run_recent_popularity.py test   E01, E03, E04, E05 di test dengan N dari configs/popularity.yaml

Sumber event popularitas = history harness (validation: train bersih + val bersih;
test: train bersih + val bersih + test); hanya event sebelum pred_ts yang dipakai.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.candidates.baselines import cart_echo, global_popularity, item_popularity  # noqa: E402
from recsys.candidates.recent import recent_popularity  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.harness import evaluate  # noqa: E402

K = 10
GRID = [1, 3, 7, 14, 30, None]  # None = semua event sebelum pred_ts
SEGMENTS = ["semua", "baru", "kembali", "semua tanpa berat (D3)", "tanpa history", "dengan history"]


def label(days: int | None) -> str:
    return "tanpa batas" if days is None else f"{days} hari"


def fmt(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def load_recent_days() -> int | None:
    """`recent_days` dari configs/popularity.yaml; 0 berarti tanpa batas."""
    cfg = read_simple_yaml(CONFIG_DIR / "popularity.yaml")
    if "recent_days" not in cfg:
        raise KeyError("recent_days tidak ada di configs/popularity.yaml; jalankan langkah val dulu")
    return cfg["recent_days"] or None


def print_rows(name: str, summary: pd.DataFrame) -> None:
    for seg in SEGMENTS:
        r = summary.loc[seg]
        print(f"| {name} | {seg} | {int(r['pembeli']):,} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["val", "test"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()

    t0 = time.time()
    ev = load_events(args.raw_dir)
    cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, test, _ = temporal_split(ev, cfg["val_days"], cfg["test_days"])
    ctrain, cval, ctest = clean_split(train, val, test, load_max_events())
    static = item_popularity(ctrain)

    if args.step == "val":
        window, history, prior = cval, pd.concat([ctrain, cval]), train
        print("| N | Recall@10 semua | NDCG@10 semua | Recall@10 tanpa history | Recall@10 dengan history |")
        print("|---|---|---|---|---|")
        _, s = evaluate(global_popularity(static), window, history, prior, k=K)
        print(f"| E01 (statis) | {fmt(s.loc['semua', 'recall@10'])} | {fmt(s.loc['semua', 'ndcg@10'])} | "
              f"{fmt(s.loc['tanpa history', 'recall@10'])} | {fmt(s.loc['dengan history', 'recall@10'])} |")
        scores = {}
        for days in GRID:
            _, s = evaluate(recent_popularity(history, days, static), window, history, prior, k=K)
            scores[days] = (s.loc["semua", "recall@10"], s.loc["semua", "ndcg@10"])
            print(f"| {label(days)} | {fmt(scores[days][0])} | {fmt(scores[days][1])} | "
                  f"{fmt(s.loc['tanpa history', 'recall@10'])} | {fmt(s.loc['dengan history', 'recall@10'])} |")
        best = max(GRID, key=lambda d: scores[d])  # Recall@10, lalu NDCG@10
        print(f"\nN terpilih (aturan: Recall@10 semua tertinggi, seri -> NDCG@10): {label(best)}")
        print(f"Tulis ke configs/popularity.yaml: recent_days: {best or 0}")
    else:
        days = load_recent_days()
        window, history, prior = ctest, pd.concat([ctrain, cval, ctest]), pd.concat([train, val])
        recent = recent_popularity(history, days, static)
        models = {
            "E01": global_popularity(static),
            f"E04 ({label(days)})": recent,
            "E03": cart_echo(static),
            f"E05 ({label(days)})": cart_echo(static, fill=recent),
        }
        print("| Run | Segmen | Pembeli | Recall@10 | NDCG@10 |")
        print("|---|---|---|---|---|")
        for name, model in models.items():
            _, s = evaluate(model, window, history, prior, k=K)
            print_rows(name, s)
    print(f"\n_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
