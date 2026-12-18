"""Summarise RetailRocket and preview the time-based split.

Writes a Markdown report (default docs/data-check.md) with:
  - rows, unique visitors and items, event-type counts and the view -> cart -> buy funnel
  - time range and events per day
  - sparsity of the visitor x item matrix (all events, and purchases only)
  - events per visitor (heavy visitors are bot candidates for cleaning)
  - category coverage from the item properties (skip with --skip-properties)
  - the train / validation / test windows, and how many test buyers and
    bought items were already seen in train (the cold-start share)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import read_simple_yaml  # noqa: E402
from recsys.data.load import load_category_map, load_category_tree, load_events, missing_files  # noqa: E402
from recsys.data.split import seen_share, temporal_split  # noqa: E402


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def table(rows: list[tuple], header: tuple) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


def sparsity(df: pd.DataFrame) -> tuple[int, float]:
    pairs = len(df[["visitorid", "itemid"]].drop_duplicates())
    cells = df["visitorid"].nunique() * df["itemid"].nunique()
    return pairs, 1 - pairs / cells if cells else float("nan")


def shown_path(path: Path) -> str:
    """Path relative to the repo root (e.g. `data/raw`); paths outside the repo are shown as given."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def report(raw_dir: Path, val_days: int, test_days: int, skip_properties: bool) -> str:
    t0 = time.time()
    ev = load_events(raw_dir)
    etype = ev["event"].astype(str)
    out = ["# Data check: RetailRocket", ""]
    out.append(f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC from `{shown_path(raw_dir)}`.")
    out.append("")

    # --- overview
    counts = etype.value_counts()
    n_view, n_cart, n_tx = (int(counts.get(k, 0)) for k in ("view", "addtocart", "transaction"))
    out += ["## Overview", ""]
    out += table(
        [
            ("Events", f"{len(ev):,}"),
            ("Unique visitors", f"{ev['visitorid'].nunique():,}"),
            ("Unique items", f"{ev['itemid'].nunique():,}"),
            ("Transactions (unique ids)", f"{ev['transactionid'].nunique():,}"),
            ("Visitors with >= 1 purchase", f"{ev.loc[etype == 'transaction', 'visitorid'].nunique():,}"),
        ],
        ("Measure", "Value"),
    )
    out += ["", "### Event types", ""]
    out += table(
        [(k, f"{int(v):,}", pct(v / len(ev))) for k, v in counts.items()],
        ("Event", "Count", "Share"),
    )
    out += [
        "",
        f"Funnel: addtocart / view = {pct(n_cart / n_view) if n_view else 'n/a'}, "
        f"transaction / addtocart = {pct(n_tx / n_cart) if n_cart else 'n/a'}.",
        "",
    ]

    # --- time
    daily = ev.groupby(ev["ts"].dt.floor("D")).size()
    out += ["## Time range", ""]
    out += table(
        [
            ("First event (UTC)", f"{ev['ts'].min():%Y-%m-%d %H:%M}"),
            ("Last event (UTC)", f"{ev['ts'].max():%Y-%m-%d %H:%M}"),
            ("Days covered", f"{daily.size}"),
            ("Events per day: min / median / max", f"{daily.min():,} / {int(daily.median()):,} / {daily.max():,}"),
        ],
        ("Measure", "Value"),
    )
    out.append("")

    # --- sparsity and activity
    pairs_all, sp_all = sparsity(ev)
    pairs_tx, sp_tx = sparsity(ev[etype == "transaction"])
    per_visitor = ev.groupby("visitorid").size()
    q = per_visitor.quantile([0.5, 0.9, 0.99])
    out += ["## Sparsity and activity", ""]
    out += table(
        [
            ("Visitor-item pairs, all events", f"{pairs_all:,}", f"sparsity {pct(sp_all)}"),
            ("Visitor-item pairs, purchases", f"{pairs_tx:,}", f"sparsity {pct(sp_tx)}"),
            (
                "Events per visitor: median / p90 / p99 / max",
                f"{q[0.5]:.0f} / {q[0.9]:.0f} / {q[0.99]:.0f} / {per_visitor.max():,}",
                "",
            ),
            ("Visitors with a single event", f"{(per_visitor == 1).sum():,}", pct((per_visitor == 1).mean())),
        ],
        ("Measure", "Value", "Note"),
    )
    top = per_visitor.nlargest(5)
    out += ["", "Heaviest visitors (bot candidates for the cleaning step):", ""]
    out += table([(int(v), f"{int(n):,}") for v, n in top.items()], ("visitorid", "Events"))
    out.append("")

    # --- categories
    if not skip_properties:
        cat_map = load_category_map(raw_dir)
        tree = load_category_tree(raw_dir)
        items = pd.Index(ev["itemid"].unique())
        covered = items.isin(cat_map.index).mean()
        out += ["## Categories", ""]
        out += table(
            [
                ("Items with a categoryid", f"{len(cat_map):,}"),
                ("Event items that have a category", pct(covered)),
                ("Categories in category_tree.csv", f"{len(tree):,}"),
                ("Root categories (no parent)", f"{int(tree['parentid'].isna().sum()):,}"),
            ],
            ("Measure", "Value"),
        )
        out.append("")

    # --- split
    train, val, test, b = temporal_split(ev, val_days, test_days)
    out += ["## Time-based split", ""]
    out.append(f"Validation = {val_days} days, test = last {test_days} days (edit `configs/split.yaml`).")
    out.append("")
    rows = []
    for name, part, lo, hi in (
        ("train", train, b.start, b.val_start),
        ("val", val, b.val_start, b.test_start),
        ("test", test, b.test_start, b.end),
    ):
        tx = part[part["event"].astype(str) == "transaction"]
        rows.append(
            (name, f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}", f"{len(part):,}", f"{part['visitorid'].nunique():,}",
             f"{part['itemid'].nunique():,}", f"{len(tx):,}")
        )
    out += table(rows, ("Window", "From", "To", "Events", "Visitors", "Items", "Purchases"))
    test_tx = test[test["event"].astype(str) == "transaction"]
    val_tx = val[val["event"].astype(str) == "transaction"]
    history = pd.concat([train, val])
    out += [
        "",
        "Cold-start check (purchases are the label):",
        "",
    ]
    out += table(
        [
            ("Val buyers seen in train", pct(seen_share(train["visitorid"], val_tx["visitorid"]))),
            ("Val bought items seen in train", pct(seen_share(train["itemid"], val_tx["itemid"]))),
            ("Test buyers seen in train + val", pct(seen_share(history["visitorid"], test_tx["visitorid"]))),
            ("Test bought items seen in train + val", pct(seen_share(history["itemid"], test_tx["itemid"]))),
        ],
        ("Measure", "Share"),
    )
    out += [
        "",
        "A low share of buyers seen before means many test buyers are new visitors, "
        "so popularity and category fallbacks will matter.",
        "",
        f"_Report took {time.time() - t0:.0f} s._",
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "data-check.md")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "split.yaml")
    ap.add_argument("--skip-properties", action="store_true", help="skip the large item property files")
    args = ap.parse_args()

    missing = missing_files(args.raw_dir)
    if missing:
        raise SystemExit(f"Missing in {args.raw_dir}: {missing}. Run scripts/download_data.py first.")
    cfg = read_simple_yaml(args.config)
    text = report(args.raw_dir, cfg.get("val_days", 14), cfg.get("test_days", 14), args.skip_properties)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
