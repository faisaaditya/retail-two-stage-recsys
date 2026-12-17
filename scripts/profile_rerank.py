"""Rincian waktu satu request `/recommend` per tahap, di dalam proses (tanpa HTTP); tidak mengubah apa pun.

  python scripts/profile_rerank.py --visitors 30          # sekitar 1 menit (memuat data seperti API)
  python scripts/profile_rerank.py --visitors 30 --cprofile

Visitor dengan history diambil acak dengan seed tetap. Tahap E08 mengikuti `build_features` lalu
`rank_frame`; tahap E07-first mengikuti `candidates` dengan k = 10. Angka = median dan p95 per tahap (ms).
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.api.service import load_service  # noqa: E402
from recsys.candidates.baselines import echo_lists  # noqa: E402
from recsys.candidates.covisit import covisit_scores  # noqa: E402
from recsys.features import build  # noqa: E402
from recsys.ranker.lgbm import rank_frame  # noqa: E402


def stages(s, v: int) -> dict[str, float]:
    t = {}
    clock = time.perf_counter

    def mark(name, t0):
        t[name] = (clock() - t0) * 1000
        return clock()

    t0 = t_all = clock()
    req = pd.DataFrame({"visitorid": [v], "pred_ts": [s.now_ms]})
    hist = s.history(v)
    t0 = mark("history lookup", t0)
    # E07-first (k = 10), dipecah sama seperti candidates()
    echo_lists(hist)
    t0 = mark("E07: echo", t0)
    covisit_scores(hist, s.ctx.table, s.ctx.n_seeds)
    t0 = mark("E07: co-visitation", t0)
    s.ctx.fill(req, hist, 20)
    t0 = mark("E07: popularitas 7 hari (fill)", t0)
    build.candidates(req, hist, s.ctx, 10)
    t0 = mark("E07: candidates() utuh, k=10", t0)
    # E08: build_features dengan n = candidate_n, lalu ranker
    t1 = clock()
    cands = build.candidates(req, hist, s.ctx, s.n)
    t0 = mark("E08: kandidat (n=200)", t0)
    out = build._request_features(cands, hist, s.ctx.gap_minutes)
    t0 = mark("E08: fitur pembeli & pembeli x item", t0)
    out = build._covisit_features(out, hist, s.ctx)
    t0 = mark("E08: fitur co-visitation", t0)
    out = build._item_and_category_features(out, hist, s.ctx)
    t0 = mark("E08: fitur item 7 hari & kategori", t0)
    out[build.FEATURES] = out[build.FEATURES].astype("float64")
    feats = out[["visitorid", "pred_ts", "itemid", *build.FEATURES]].reset_index(drop=True)
    t0 = mark("E08: rapikan frame", t0)
    t["E08: build_features total"] = (clock() - t1) * 1000
    s.booster.predict(feats[build.FEATURES].to_numpy())
    t0 = mark("E08: LightGBM predict (200 baris)", t0)
    rank_frame(feats, s.booster, 10, s.history_only)
    t0 = mark("E08: rank_frame (predict + urut)", t0)
    t["semua tahap di atas"] = (clock() - t_all) * 1000
    t["(history: jumlah event)"] = float(len(hist))
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--model", type=Path, default=ROOT / "data" / "models" / "e08_lgbm.txt")
    ap.add_argument("--visitors", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cprofile", action="store_true", help="juga cetak 25 fungsi teratas (cumulative) untuk E08")
    args = ap.parse_args()
    t0 = time.time()
    s = load_service(args.raw_dir, args.model)
    if s.booster is None:
        raise SystemExit(f"model E08 tidak ada di {args.model}")
    print(f"Layanan dimuat dalam {time.time() - t0:.0f} s")
    ids = s.events["visitorid"].drop_duplicates().sample(n=args.visitors, random_state=args.seed).tolist()
    stages(s, ids[0])  # pemanasan
    rows = pd.DataFrame([stages(s, v) for v in ids])
    print(f"\n{len(ids)} visitor dengan history (seed {args.seed}); ms per request\n")
    print("| Tahap | Median ms | p95 ms |\n|---|---|---|")
    for c in rows.columns:
        print(f"| {c} | {rows[c].median():.1f} | {np.percentile(rows[c], 95):.1f} |")
    if args.cprofile:
        pr = cProfile.Profile()
        pr.enable()
        for v in ids:
            f = build.build_features(pd.DataFrame({"visitorid": [v], "pred_ts": [s.now_ms]}), s.history(v), s.ctx, s.n)
            rank_frame(f, s.booster, 10, s.history_only)
        pr.disable()
        print(f"\ncProfile E08 untuk {len(ids)} request (cumulative):")
        pstats.Stats(pr).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
