"""AC3 check (docs/PRD.md): main model E07-first against global popularity E01 on test, all buyers.

  python scripts/run_ac3.py

Same setup as `run_baselines.py` (E01: popularity from clean train) and `run_covisit.py test`
(E07-first: co-visitation table from clean train + clean val, fill = E04). Prints Recall@10 and NDCG@10
for both models and the paired bootstrap per buyer of E07-first minus E01 (configs/eval.yaml:
bootstrap_samples, bootstrap_seed), the same method as AC4. AC3 is met when the 95% interval is above
zero for both metrics.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_covisit import UNIFORM, intent_weights, load_covisit_config  # noqa: E402

from recsys.candidates.baselines import global_popularity, item_popularity  # noqa: E402
from recsys.candidates.covisit import build_covisitation, covisit_model  # noqa: E402
from recsys.candidates.recent import recent_popularity  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.compare import load_bootstrap_settings, paired_bootstrap  # noqa: E402
from recsys.evaluation.harness import evaluate, load_session_gap_minutes  # noqa: E402
from recsys.formatting import fmt  # noqa: E402

K = 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()
    t0 = time.time()

    ev = load_events(args.raw_dir)
    cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, test, _ = temporal_split(ev, cfg["val_days"], cfg["test_days"])
    ctrain, cval, ctest = clean_split(train, val, test, load_max_events())
    static = item_popularity(ctrain)
    window, history, prior = ctest, pd.concat([ctrain, cval, ctest]), pd.concat([train, val])
    days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"] or None
    cc = load_covisit_config()
    table = build_covisitation(pd.concat([ctrain, cval]), gap_minutes=load_session_gap_minutes(),
                               weights=intent_weights(cc) if cc["intent_weights"] else UNIFORM,
                               normalize=bool(cc["cosine"]), max_session_items=cc["max_session_items"],
                               top_m=cc["top_m"])
    models = {
        "E01": global_popularity(static),
        "E07-first": covisit_model(table, cc["n_seeds"], "first", recent_popularity(history, days, static), static),
    }
    per_buyer = {}
    print("| Run | Segment | Buyers | Recall@10 | NDCG@10 |\n|---|---|---|---|---|")
    for name, model in models.items():
        pb, summary = evaluate(model, window, history, prior, k=K)
        per_buyer[name] = pb.set_index("visitorid")
        r = summary.loc["all"]
        print(f"| {name} | all | {int(r['buyers']):,} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} |")

    samples, seed = load_bootstrap_settings()
    print(f"\nPaired difference E07-first - E01 (bootstrap per buyer, {samples:,} samples, seed {seed}, "
          "95% interval):\n")
    print("| Run | Segment | Metric | Difference | 95% interval | Wins / losses | AC3 |")
    print("|---|---|---|---|---|---|---|")
    for metric in ("recall@10", "ndcg@10"):
        r = paired_bootstrap(per_buyer["E07-first"][metric], per_buyer["E01"][metric])
        print(f"| E07-first | all | {metric} | {fmt(r.mean)} | [{fmt(r.low)}, {fmt(r.high)}] | {r.wins} / {r.losses} | "
              f"{'met' if r.low > 0 else 'not met'} |")
    print(f"\n_Finished in {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
