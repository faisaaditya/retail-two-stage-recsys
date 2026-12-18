"""Extra metrics for E00 to E05 on the test window (docs/experiments.md, DESIGN.md).

- MAP@10 per segment (next to Recall@10 and NDCG@10).
- Coverage@10 over two catalogues (decided 2026-12-17): main = items with events in clean
  train; comparison = items bought in clean train.
- Long-tail share@10 (APLT): head items = the most popular items (unique buyers in clean train, the same
  as E01) that cover `long_tail_head_percent` (configs/eval.yaml) of train purchases.
- Candidate recall@N with N = `candidate_n` (configs/eval.yaml); recall@N per buyer, definition D2.
Data settings are the same as scripts/run_baselines.py and run_recent_popularity.py.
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
from recsys.formatting import fmt  # noqa: E402

SEED = 42
K = 10
MAIN_SEGMENTS = ["all", "without history", "with history"]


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
    catalogues = {"train items": set(static), "items bought in train": set(buyers_per_item.index)}
    head_percent = load_long_tail_head_percent()
    head = head_items(buyers_per_item, head_percent / 100)
    candidate_n = load_candidate_n()

    print(f"Catalogues: train items {len(catalogues['train items']):,} (main), "
          f"items bought in train {len(catalogues['items bought in train']):,} (comparison).")
    print(f"Head items: {head_percent}% of train purchases = {len(head):,} items. "
          f"Candidate recall: N = {candidate_n}.\n")

    acc_rows, cat_rows, cand_rows = [], [], []
    for name, model in models.items():
        per_buyer, summary = evaluate(model, window, history, prior, k=K)
        for seg in summary.index:
            r = summary.loc[seg]
            acc_rows.append(f"| {name} | {seg} | {int(r['buyers']):,} | {fmt(r['recall@10'])} | "
                            f"{fmt(r['ndcg@10'])} | {fmt(r['map@10'])} |")
        for seg in MAIN_SEGMENTS:
            lists = segments(per_buyer)[seg]["recommended"]
            cov = [fmt(coverage(lists, c)) for c in catalogues.values()]
            n_unique = len({item for items in lists for item in items})
            tail = fmt(long_tail_share(lists, head))
            cat_rows.append(f"| {name} | {seg} | {n_unique:,} | " + " | ".join(cov) + f" | {tail} |")
        _, s_n = evaluate(model, window, history, prior, k=candidate_n)
        for seg in MAIN_SEGMENTS:
            cand_rows.append(f"| {name} | {seg} | {fmt(s_n.loc[seg, f'recall@{candidate_n}'])} |")

    print("### Accuracy per segment (K = 10)\n")
    print("| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |\n|---|---|---|---|---|---|")
    print("\n".join(acc_rows))
    print("\n### Coverage@10 and long-tail share@10\n")
    print("| Run | Segment | Unique items | Coverage: train items (main) | Coverage: items bought in train | "
          f"Long-tail (head {head_percent}%) |")
    print("|---|---|---|---|---|---|")
    print("\n".join(cat_rows))
    print("\n### Candidate recall@N\n")
    print(f"| Run | Segment | Candidate recall@{candidate_n} |")
    print("|---|---|---|")
    print("\n".join(cand_rows))
    print(f"\n_Finished in {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
