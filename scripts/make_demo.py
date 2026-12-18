"""Static HTML demo (demo/index.html): test buyers, their history, and the top-10 of E07-first vs E08.

  python scripts/make_demo.py            # about 10 minutes if the E08 model is not saved yet

Data, candidate and ranker settings are the same as `python scripts/run_ranker.py test`
(configs/ranker.yaml). The E08 model is saved in data/models/e08_lgbm.txt (not committed) and
reused on later runs. Buyers are chosen with a fixed seed from several groups
(recsys.report.GROUPS), failed examples included.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_ranker import Setup, final_booster  # noqa: E402

from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.evaluation.harness import history_before  # noqa: E402
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from recsys.ranker.lgbm import rank_frame  # noqa: E402
from recsys.report import Case, render_html, select_buyers, summary_rows  # noqa: E402

K = 10
INTRO = (
    "<p>What would each shopper buy on their next visit? Real buyers from the last 14 days of the RetailRocket "
    "data, with each model's top-10 guesses shown next to what they actually bought.</p>"
    '<p class="how">How to read: open a group, compare the two lists in each card, and look for the '
    "&#10003; green rows. The models only saw what happened before the visit.</p>"
)
MODELS = (
    '<div class="models"><div class="model"><b>E07-first: main model</b>Products the shopper already put in the '
    "cart or looked at, then products other shoppers viewed together with those, then the best sellers of the "
    'last 7 days.</div><div class="model e08"><b>E08: optional reranker</b>A learned model (LightGBM) re-orders '
    "the same 200 candidates. Used only for shoppers with history; others get the E07-first list.</div></div>"
)
FOOTER = ("Buyers picked at random (seed {seed}), two per group, failures included. "
          "Full results: README and docs/experiments.md.")


def top_lists(frame: pd.DataFrame) -> dict[int, list[int]]:
    f = frame.sort_values(["visitorid", "rank"])
    return f.groupby("visitorid")["itemid"].agg(list).to_dict()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "index.html")
    ap.add_argument("--model", type=Path, default=ROOT / "data" / "models" / "e08_lgbm.txt")
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    rc = read_simple_yaml(CONFIG_DIR / "ranker.yaml")
    s = Setup(args.raw_dir)
    ev = s.eval_setup("test")
    lab, targets = s.labelled(ev["window"], ev["visible"], ev["ctx"])

    if args.model.is_file():
        booster = lgb.Booster(model_file=str(args.model))
    else:
        booster = final_booster(s, rc)
        args.model.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(args.model))

    e07 = top_lists(lab[lab["src_pos"] <= K].rename(columns={"src_pos": "rank"}))
    e08 = top_lists(rank_frame(lab, booster, K, history_only=bool(rc["history_only"])))
    history = history_before(ev["visible"], targets)
    has_history = set(history["visitorid"].unique())

    rows = []
    for v, rel in zip(targets["visitorid"], targets["relevant"], strict=False):
        a, b = e07.get(v, []), e08.get(v, [])
        rows.append({"visitorid": v, "has_history": v in has_history,
                     "e07_hits": len(set(a) & rel), "e08_hits": len(set(b) & rel),
                     "e07_ndcg": ndcg_at_k(a, rel, K), "e08_ndcg": ndcg_at_k(b, rel, K),
                     "e07_recall": recall_at_k(a, rel, K), "e08_recall": recall_at_k(b, rel, K)})
    per_buyer = pd.DataFrame(rows)
    m = per_buyer[["e07_recall", "e08_recall", "e07_ndcg", "e08_ndcg"]].mean()
    print(f"Check (must match experiments.md, E08 test): Recall@10 E07-first {m['e07_recall']:.4f}, "
          f"E08 {m['e08_recall']:.4f}; NDCG@10 E07-first {m['e07_ndcg']:.4f}, E08 {m['e08_ndcg']:.4f}")
    n_hist = int(per_buyer["has_history"].sum())
    headline = [
        ("Recall@10", f"{m['e07_recall']:.4f} \u2192 {m['e08_recall']:.4f}",
         "E07-first \u2192 E08 (gain not significant)"),
        ("NDCG@10", f"{m['e07_ndcg']:.4f} \u2192 {m['e08_ndcg']:.4f}", "E07-first \u2192 E08 (significant gain)"),
        ("Test buyers", f"{len(per_buyer):,}", f"{n_hist:,} with history, {len(per_buyer) - n_hist:,} without"),
    ]

    t = targets.set_index("visitorid")
    pb = per_buyer.set_index("visitorid")
    shown = select_buyers(per_buyer, args.per_group, args.seed)
    cases = []
    for group, v in shown:
        h = history[history["visitorid"] == v].sort_values("timestamp", ascending=False)
        pos = lab.loc[lab["visitorid"] == v].set_index("itemid")["src_pos"].astype(int).to_dict()
        cases.append(Case(group, v, int(t.at[v, "pred_ts"]), sorted(t.at[v, "relevant"]),
                          h[["timestamp", "event", "itemid"]], e07.get(v, []), e08.get(v, []), pos,
                          float(pb.at[v, "e07_ndcg"]), float(pb.at[v, "e08_ndcg"])))

    html = render_html(cases, "Two-stage recommender: what will this shopper buy?", INTRO,
                       summary_rows(per_buyer, shown), headline, MODELS, FOOTER.format(seed=args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"{len(cases)} buyers -> {args.out} ({args.out.stat().st_size / 1024:.1f} KB, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
