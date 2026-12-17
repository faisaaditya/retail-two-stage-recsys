"""Metrik tambahan untuk E00 sampai E05 di jendela test (docs/experiments.md, DESIGN.md).

- MAP@10 per segmen (di samping Recall@10 dan NDCG@10).
- Coverage@10 atas dua katalog (diputuskan 2026-12-17): utama = item dengan event di train
  bersih; pembanding = item yang dibeli di train bersih.
- Long-tail share@10 (APLT): item head = item terpopuler (pembeli unik di train bersih, sama
  dengan E01) yang mencakup `long_tail_head_percent` (configs/eval.yaml) dari pembelian train.
- Candidate recall@N dengan N = `candidate_n` (configs/eval.yaml); recall@N per pembeli, definisi D2.
Pengaturan data sama dengan scripts/run_baselines.py dan run_recent_popularity.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.candidates.baselines import (  # noqa: E402
    cart_echo,
    category_popularity,
    global_popularity,
    item_popularity,
    random_items,
)
from recsys.candidates.recent import recent_popularity  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_category_map, load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.harness import (  # noqa: E402
    evaluate,
    load_candidate_n,
    load_long_tail_head_percent,
    segments,
)
from recsys.evaluation.metrics import coverage, head_items, long_tail_share  # noqa: E402

SEED = 42
K = 10
MAIN_SEGMENTS = ["semua", "tanpa history", "dengan history"]


def fmt(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()

    t0 = time.time()
    ev = load_events(args.raw_dir)
    cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, test, _ = temporal_split(ev, cfg["val_days"], cfg["test_days"])
    ctrain, cval, ctest = clean_split(train, val, test, load_max_events())
    window, history, prior = ctest, pd.concat([ctrain, cval, ctest]), pd.concat([train, val])

    static = item_popularity(ctrain)
    days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"] or None
    recent = recent_popularity(history, days, static)
    models = {
        "E00": random_items(static, SEED),
        "E01": global_popularity(static),
        "E02": category_popularity(static, load_category_map(args.raw_dir)),
        "E03": cart_echo(static),
        "E04": recent,
        "E05": cart_echo(static, fill=recent),
    }

    tx = ctrain[ctrain["event"].astype(str) == "transaction"]
    buyers_per_item = tx.groupby("itemid")["visitorid"].nunique()
    catalogues = {"item train": set(static), "item dibeli di train": set(buyers_per_item.index)}
    head_percent = load_long_tail_head_percent()
    head = head_items(buyers_per_item, head_percent / 100)
    candidate_n = load_candidate_n()

    print(f"Katalog: item train {len(catalogues['item train']):,} (utama), "
          f"item dibeli di train {len(catalogues['item dibeli di train']):,} (pembanding).")
    print(f"Item head: {head_percent}% pembelian train = {len(head):,} item. Candidate recall: N = {candidate_n}.\n")

    acc_rows, cat_rows, cand_rows = [], [], []
    for name, model in models.items():
        per_buyer, summary = evaluate(model, window, history, prior, k=K)
        for seg in summary.index:
            r = summary.loc[seg]
            acc_rows.append(f"| {name} | {seg} | {int(r['pembeli']):,} | {fmt(r['recall@10'])} | "
                            f"{fmt(r['ndcg@10'])} | {fmt(r['map@10'])} |")
        for seg in MAIN_SEGMENTS:
            lists = segments(per_buyer)[seg]["recommended"]
            cov = [fmt(coverage(lists, c)) for c in catalogues.values()]
            n_unique = len({item for items in lists for item in items})
            cat_rows.append(f"| {name} | {seg} | {n_unique:,} | " + " | ".join(cov) + f" | {fmt(long_tail_share(lists, head))} |")
        _, s_n = evaluate(model, window, history, prior, k=candidate_n)
        for seg in MAIN_SEGMENTS:
            cand_rows.append(f"| {name} | {seg} | {fmt(s_n.loc[seg, f'recall@{candidate_n}'])} |")

    print("### Akurasi per segmen (K = 10)\n")
    print("| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |\n|---|---|---|---|---|---|")
    print("\n".join(acc_rows))
    print("\n### Coverage@10 dan long-tail share@10\n")
    print("| Run | Segmen | Item unik | Coverage: item train (utama) | Coverage: item dibeli di train | "
          f"Long-tail (head {head_percent}%) |")
    print("|---|---|---|---|---|---|")
    print("\n".join(cat_rows))
    print("\n### Candidate recall@N\n")
    print(f"| Run | Segmen | Candidate recall@{candidate_n} |")
    print("|---|---|---|")
    print("\n".join(cand_rows))
    print(f"\n_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
