"""Poin 5: pembeli tanpa history, diukur di VALIDATION saja (docs/experiments.md, "Pembeli tanpa history").

  python scripts/run_nohistory_val.py

Test tidak dipakai. Skrip ini tidak memilih atau mengubah model; ia mengukur empat hal untuk pembeli
validation tanpa event sebelum waktu prediksi (D1: awal sesi pembelian):
  1. E07-first dengan waktu prediksi sekarang (harus sama dengan experiments.md: 0,0499 / 0,1212);
  2. isi sesi pembelian sebelum pembelian pertama (berapa pembeli punya event, berapa yang item
     pertamanya adalah item yang dibeli);
  3. pembanding opsi B (ditunda): waktu prediksi digeser ke sesudah 1 atau 3 event pertama sesi
     pembelian, dengan dan tanpa echo. Ini BUKAN protokol evaluasi resmi; D1 tidak berubah;
  4. batas atas satu daftar yang sama untuk semua pembeli (top-10 dan top-200 item yang paling banyak
     dibeli segmen ini, memakai label; hanya batas atas, bukan model).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_covisit import UNIFORM, fmt, intent_weights, load_covisit_config  # noqa: E402

from recsys.candidates.baselines import item_popularity  # noqa: E402
from recsys.candidates.covisit import build_covisitation, covisit_model  # noqa: E402
from recsys.candidates.recent import recent_popularity  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.harness import history_before, load_session_gap_minutes, make_targets, score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()
    t0 = time.time()

    ev = load_events(args.raw_dir)
    cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, _, _ = temporal_split(ev, cfg["val_days"], cfg["test_days"])  # test dibuang di sini
    ctrain, cval, _ = clean_split(train, val, val.iloc[:0], load_max_events())
    static = item_popularity(ctrain)
    gap = load_session_gap_minutes()
    cc = load_covisit_config()
    days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"] or None
    window, history = cval, pd.concat([ctrain, cval])  # sama dengan run_covisit.py val
    fill = recent_popularity(history, days, static)
    w = intent_weights(cc) if cc["intent_weights"] else UNIFORM
    tab = build_covisitation(ctrain, gap_minutes=gap, weights=w, normalize=bool(cc["cosine"]),
                             max_session_items=cc["max_session_items"], top_m=cc["top_m"])
    models = {
        "E07-first": covisit_model(tab, cc["n_seeds"], "first", fill, static),
        "co-visitation tanpa echo": covisit_model(tab, cc["n_seeds"], "none", fill, static),
    }

    targets = make_targets(window, history, "session", gap)
    nohist = set(targets["visitorid"]) - set(history_before(history, targets)["visitorid"])
    print(f"Validation: {len(targets):,} pembeli, {len(nohist):,} tanpa history "
          f"({len(nohist) / len(targets):.1%}).\n")

    def run(model, tg: pd.DataFrame, k: int) -> pd.DataFrame:
        pb = score(model(tg[["visitorid", "pred_ts"]], history_before(history, tg), k), tg, k)
        return pb[pb["visitorid"].isin(nohist)]

    print("| Waktu prediksi | Model | Recall@10 | NDCG@10 | Candidate recall@200 |\n|---|---|---|---|---|")

    def report(label: str, tg: pd.DataFrame) -> None:
        for name, m in models.items():
            a, b = run(m, tg, 10), run(m, tg, 200)
            print(f"| {label} | {name} | {fmt(a['recall@10'].mean())} | {fmt(a['ndcg@10'].mean())} | "
                  f"{fmt(b['recall@200'].mean())} |")

    report("awal sesi pembelian (D1)", targets)

    # Event sesi pembelian sebelum pembelian pertama.
    t = targets[targets["visitorid"].isin(nohist)]
    s = history.merge(t[["visitorid", "pred_ts", "first_purchase_ts", "relevant"]], on="visitorid")
    s = s[(s["timestamp"] >= s["pred_ts"]) & (s["timestamp"] < s["first_purchase_ts"])]
    s = s.sort_values(["visitorid", "timestamp"], kind="stable")
    s["k"] = s.groupby("visitorid").cumcount()
    for n in (1, 3):
        last_ts = s[s["k"] < n].groupby("visitorid")["timestamp"].max() + 1  # n event pertama, atau semua bila kurang
        tg = targets.copy()
        shifted = tg["visitorid"].map(last_ts).fillna(tg["pred_ts"])
        tg["pred_ts"] = np.minimum(shifted, tg["first_purchase_ts"]).astype("int64")
        report(f"sesudah {n} event sesi pembelian (pembanding opsi B)", tg)

    n_ctx = s.groupby("visitorid").size()
    first = s.groupby("visitorid").first()
    same = np.array([i in r for i, r in zip(first["itemid"], first["relevant"])])
    minutes = (first["first_purchase_ts"] - first["timestamp"]) / 60_000
    print(f"\nIsi sesi pembelian sebelum pembelian pertama ({len(nohist):,} pembeli tanpa history):\n")
    print("| Ukuran | Nilai |\n|---|---|")
    print(f"| Punya >= 1 event | {len(n_ctx):,} ({len(n_ctx) / len(nohist):.1%}) |")
    print(f"| Median jumlah event | {n_ctx.median():.0f} |")
    print(f"| Item event pertama = item yang dibeli | {same.sum():,} dari {len(first):,} ({same.mean():.1%}) |")
    print(f"| Median menit dari event pertama ke pembelian | {minutes.median():.1f} |".replace(".", ","))

    rel = t.explode("relevant")
    buyers = rel.groupby("relevant")["visitorid"].nunique().sort_values(ascending=False, kind="stable")
    print("\nBatas atas satu daftar yang sama untuk semua pembeli tanpa history (memakai label):\n")
    print("| Panjang daftar | Recall |\n|---|---|")
    for k in (10, 200):
        top = set(buyers.head(k).index)
        print(f"| {k} | {fmt(np.mean([len(top & r) / len(r) for r in t['relevant']]))} |")
    print(f"\nItem unik yang dibeli: {len(buyers):,}; dibeli lebih dari satu pembeli: {(buyers > 1).sum():,}.")
    print(f"\n_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
