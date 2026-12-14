"""Small synthetic data with the RetailRocket schema, for tests and dry runs.

The numbers mean nothing. Use it only to check that the scripts run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY_MS = 86_400_000
START_MS = 1_430_000_000_000  # 2015-04-25, near RetailRocket's real start


def write_sample(out_dir: Path, n_events: int = 20_000, days: int = 60, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_visitors, n_items, n_cats = 3_000, 800, 40
    ts = np.sort(rng.integers(START_MS, START_MS + days * DAY_MS, n_events))
    visitors = rng.zipf(1.6, n_events) % n_visitors
    items = rng.zipf(1.4, n_events) % n_items
    event = rng.choice(["view", "addtocart", "transaction"], n_events, p=[0.95, 0.035, 0.015])
    txid = np.where(event == "transaction", np.arange(n_events), np.nan)
    pd.DataFrame(
        {"timestamp": ts, "visitorid": visitors, "event": event, "itemid": items, "transactionid": txid}
    ).to_csv(out / "events.csv", index=False, float_format="%.0f")

    item_cat = rng.integers(0, n_cats, n_items)
    rows = [(START_MS, i, "categoryid", str(c)) for i, c in enumerate(item_cat)]
    # a later category change for some items, to test "latest value wins"
    rows += [(START_MS + DAY_MS, i, "categoryid", str((c + 1) % n_cats)) for i, c in enumerate(item_cat) if i % 10 == 0]
    rows += [(START_MS, i, "available", "1") for i in range(n_items)]
    props = pd.DataFrame(rows, columns=["timestamp", "itemid", "property", "value"])
    half = len(props) // 2
    props.iloc[:half].to_csv(out / "item_properties_part1.csv", index=False)
    props.iloc[half:].to_csv(out / "item_properties_part2.csv", index=False)

    parents = [pd.NA] * 5 + list(rng.integers(0, 5, n_cats - 5))
    pd.DataFrame({"categoryid": range(n_cats), "parentid": pd.array(parents, dtype="Int64")}).to_csv(
        out / "category_tree.csv", index=False
    )
    return out
