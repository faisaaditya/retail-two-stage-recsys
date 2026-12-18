"""Run baselines E00 to E03 (and the E03-purchase reference) through the evaluation harness.

Popularity is computed from the cleaned train window (D3). Each baseline is evaluated on
validation and test with the purchase-session-start cutoff; E03-purchase uses the cutoff at
the first purchase time and is a reference only.

  validation: history = clean train + clean val,        prior = raw train
  test:       history = clean train + clean val + test, prior = raw train + val

Results are printed as Markdown (copied into docs/experiments.md).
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
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_category_map, load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.harness import evaluate, history_before, make_targets  # noqa: E402

SEED = 42  # E00, first seed in DESIGN.md
K = 10
SEGMENTS = ["semua", "baru", "kembali", "semua tanpa berat (D3)", "tanpa history", "dengan history"]


def echo_ceiling(window: pd.DataFrame, history: pd.DataFrame, cutoff: str) -> tuple[float, float]:
    """Share of bought items that were already in the buyer's add-to-carts/views before the prediction time.

    Returned two ways: mean per buyer, and share over all (buyer, item) pairs.
    """
    targets = make_targets(window, history, cutoff)
    h = history_before(history, targets)
    seen = h[h["event"].astype(str).isin(["addtocart", "view"])].groupby("visitorid")["itemid"].agg(set)
    hits = [(len(rel & seen.get(v, set())), len(rel)) for v, rel in zip(targets["visitorid"], targets["relevant"])]
    per_buyer = sum(a / b for a, b in hits) / len(hits)
    pooled = sum(a for a, _ in hits) / sum(b for _, b in hits)
    return per_buyer, pooled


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
    popularity = item_popularity(ctrain)
    category_of = load_category_map(args.raw_dir)

    models = {
        "E00": (random_items(popularity, SEED), "session"),
        "E01": (global_popularity(popularity), "session"),
        "E02": (category_popularity(popularity, category_of), "session"),
        "E03": (cart_echo(popularity), "session"),
        "E03-purchase": (cart_echo(popularity), "purchase"),
    }
    windows = {
        "val": (cval, pd.concat([ctrain, cval]), train),
        "test": (ctest, pd.concat([ctrain, cval, ctest]), pd.concat([train, val])),
    }

    print(f"Popularitas dari train bersih: {len(popularity):,} item. Kategori diketahui: {len(category_of):,} item.\n")
    for wname, (window, history, prior) in windows.items():
        print(f"## {wname}\n")
        print("| Run | Segmen | Pembeli | Recall@10 | NDCG@10 |")
        print("|---|---|---|---|---|")
        for name, (model, cutoff) in models.items():
            _, summary = evaluate(model, window, history, prior, k=K, cutoff=cutoff)
            for seg in SEGMENTS:
                row = summary.loc[seg]
                print(f"| {name} | {seg} | {int(row['pembeli']):,} | {fmt(row['recall@10'])} | {fmt(row['ndcg@10'])} |")
        print()
        for cutoff in ("session", "purchase"):
            per_buyer, pooled = echo_ceiling(window, history, cutoff)
            print(f"Batas atas cart/view-echo ({wname}, cutoff {cutoff}): "
                  f"rata-rata per pembeli {fmt(per_buyer)}, per item {fmt(pooled)}")
        print()
    print(f"_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
