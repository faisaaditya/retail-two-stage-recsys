"""Static HTML demo (demo/index.html): test buyers, their history, and the top-10 of E07-first vs E08.

  python scripts/make_demo.py            # about 10 minutes if the E08 model is not saved yet
  python scripts/make_demo.py --dashboard   # also writes demo/dashboard.html (recsys.dashboard)

Data, candidate and ranker settings are the same as `python scripts/run_ranker.py test`
(configs/ranker.yaml). The E08 model is saved in data/models/e08_lgbm.txt (not committed) and
reused on later runs. Buyers are chosen with a fixed seed from several groups
(recsys.report.GROUPS), failed examples included.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_ranker import Setup, final_booster  # noqa: E402

from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.dashboard import (  # noqa: E402
    DashboardData,
    SegmentRow,
    SourceError,
    cross_check,
    parse_experiments,
    parse_latency,
    render_dashboard,
)
from recsys.evaluation.compare import paired_bootstrap  # noqa: E402
from recsys.evaluation.harness import history_before  # noqa: E402
from recsys.evaluation.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from recsys.ranker.lgbm import rank_frame  # noqa: E402
from recsys.report import (  # noqa: E402
    GROUPS,
    WIB,
    Case,
    _history,
    _rec_list,
    _time,
    render_html,
    select_buyers,
    summary_rows,
)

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
          "Full results: README and docs/experiments.md. "
          '<a href="dashboard.html">Evaluation and serving dashboard</a>.')
DASHBOARD_VISITOR = 83600  # example buyer on the dashboard (group "With history: E08 improves on E07-first")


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
    ap.add_argument("--dashboard", action="store_true", help="also write the evaluation and serving dashboard")
    ap.add_argument("--dashboard-out", type=Path, default=ROOT / "demo" / "dashboard.html")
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

    def make_case(group: str, v: int) -> Case:
        h = history[history["visitorid"] == v].sort_values("timestamp", ascending=False)
        pos = lab.loc[lab["visitorid"] == v].set_index("itemid")["src_pos"].astype(int).to_dict()
        return Case(group, v, int(t.at[v, "pred_ts"]), sorted(t.at[v, "relevant"]),
                    h[["timestamp", "event", "itemid"]], e07.get(v, []), e08.get(v, []), pos,
                    float(pb.at[v, "e07_ndcg"]), float(pb.at[v, "e08_ndcg"]))

    cases = [make_case(group, v) for group, v in shown]

    html = render_html(cases, "Two-stage recommender: what will this shopper buy?", INTRO,
                       summary_rows(per_buyer, shown), headline, MODELS, FOOTER.format(seed=args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"{len(cases)} buyers -> {args.out} ({args.out.stat().st_size / 1024:.1f} KB, {time.time() - t0:.0f} s)")

    if args.dashboard:
        cand = lab.sort_values(["visitorid", "src_pos"]).groupby("visitorid")["itemid"].agg(list).to_dict()
        per_buyer["e07_recall200"] = [recall_at_k(cand.get(v, []), rel, s.n)
                                      for v, rel in zip(targets["visitorid"], targets["relevant"], strict=False)]
        data = dashboard_data(s, per_buyer, shown, make_case)
        args.dashboard_out.write_text(render_dashboard(data), encoding="utf-8")
        print(f"dashboard -> {args.dashboard_out} ({args.dashboard_out.stat().st_size / 1024:.1f} KB)")


def git_state() -> str:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "--short", "HEAD") or "unknown"
    return head + (" (with uncommitted changes)" if git("status", "--porcelain", "--untracked-files=no") else "")


def dashboard_data(s: Setup, per_buyer: pd.DataFrame, shown, make_case) -> DashboardData:
    """Dashboard numbers: recomputed here, baselines and latency parsed from docs; stops on any mismatch."""
    n_all, n_with = len(per_buyer), int(per_buyer["has_history"].sum())
    n_without = n_all - n_with
    exp = parse_experiments((ROOT / "docs" / "experiments.md").read_text(encoding="utf-8"),
                            f"{n_all:,}", f"{n_with:,}", f"{n_without:,}")
    lat = parse_latency((ROOT / "docs" / "latency.md").read_text(encoding="utf-8"))
    pb = per_buyer.set_index("visitorid")
    hist, nohist = pb[pb["has_history"]], pb[~pb["has_history"]]
    boot = {m: paired_bootstrap(pb[f"e08_{k}"], pb[f"e07_{k}"])
            for m, k in (("recall@10", "recall"), ("ndcg@10", "ndcg"))}
    recomputed = {
        "E07-first Recall@10": pb["e07_recall"].mean(), "E08 Recall@10": pb["e08_recall"].mean(),
        "E07-first NDCG@10": pb["e07_ndcg"].mean(), "E08 NDCG@10": pb["e08_ndcg"].mean(),
        "E07-first Recall@10 with history": hist["e07_recall"].mean(),
        "E08 Recall@10 with history": hist["e08_recall"].mean(),
        "E07-first Recall@10 without history": nohist["e07_recall"].mean(),
        "E08 Recall@10 without history": nohist["e08_recall"].mean(),
        "E07-first candidate recall@200": pb["e07_recall200"].mean(),
    }
    for m, r in boot.items():
        recomputed |= {f"bootstrap {m} difference": r.mean, f"bootstrap {m} low": r.low, f"bootstrap {m} high": r.high}
    documented = {
        "E07-first Recall@10": exp.recall["E07-first"], "E08 Recall@10": exp.recall["E08"],
        "E07-first NDCG@10": exp.ndcg["E07-first"], "E08 NDCG@10": exp.ndcg["E08"],
        "E07-first candidate recall@200": exp.e07_recall_at_200,
    }
    for (run, seg), v in exp.segment_recall.items():
        documented[f"{run} Recall@10 {seg}"] = v
    for m, (d, lo, hi) in exp.bootstrap.items():
        documented |= {f"bootstrap {m} difference": d, f"bootstrap {m} low": lo, f"bootstrap {m} high": hi}
    problems = cross_check(recomputed, documented)
    if problems:
        raise SourceError("recomputed numbers do not match docs/experiments.md:\n  " + "\n  ".join(problems))

    summary = {name: (b, r7, r8) for name, b, _, r7, r8 in summary_rows(per_buyer, shown)}
    improves = "With history: E08 improves on E07-first"
    group_of = {name: cond(per_buyer) for name, cond in GROUPS}
    in_group = per_buyer.loc[group_of[improves], "visitorid"].tolist()
    if DASHBOARD_VISITOR not in in_group:
        raise SourceError(f"visitor {DASHBOARD_VISITOR} is not in the group {improves!r}")
    case = make_case(improves, DASHBOARD_VISITOR)

    def row(label: str, key: str, level: int = 0, **kw) -> SegmentRow:
        b, r7, r8 = summary[key]
        return SegmentRow(label, b, r7, r8, level=level, **kw)

    segments = [
        row("all", "All test buyers", main_recall=pb["e07_recall"].mean(), rerank_recall=pb["e08_recall"].mean()),
        row("with history", "With history", share=n_with / n_all, main_recall=hist["e07_recall"].mean(),
            rerank_recall=hist["e08_recall"].mean()),
        row("reranker improves", improves, 1),
        row("hit by both", "With history: hit by both", 1),
        row("reranker worse", "With history: E08 worse than E07-first", 1),
        row("missed by both", "With history: missed by both", 1),
        SegmentRow("without history", n_without, summary["No history"][1], None, nohist["e07_recall"].mean(), None,
                   n_without / n_all),
    ]
    test_days = (s.bounds.end - s.bounds.test_start).days
    val_days = (s.bounds.test_start - s.bounds.val_start).days
    test_from, test_to = s.bounds.test_start.date(), s.bounds.end.date()
    subtitle = (f"RetailRocket test window {test_days} days ({test_from} to {test_to}) \u00b7 {n_all:,} buyers "
                f"({n_with:,} with history, {n_without:,} without history) \u00b7 rule-based candidate list "
                "(main model) vs LightGBM reranker")
    provenance = (f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC \u00b7 git {git_state()} \u00b7 split: train "
                  f"{s.train['ts'].min().date()} to {s.bounds.val_start.date()}, validation {val_days} days, "
                  f"test {test_days} days (configs/split.yaml)")
    e07, e08 = case.e07, case.e08
    bought = set(case.bought)
    moves = [f"item {i}: #{e07.index(i) + 1} \u2192 #{e08.index(i) + 1}" for i in case.bought if i in e07 and i in e08]
    seen = set(case.history["itemid"].tolist())
    card = (f'<p class="meta">Visitor {case.visitorid} \u00b7 group: reranker improves \u00b7 prediction time '
            f"{_time(case.pred_ts, WIB)} WIB ({_time(case.pred_ts)} UTC)</p>"
            f'<p>Bought in test window: {", ".join(f"<span class=chip>item {i}</span>" for i in case.bought)}</p>'
            f'<p class="move">\u2713 Bought {"; ".join(moves)} (main model \u2192 reranker)</p>'
            f"<h3>History before the visit</h3>{_history(case, bought)}"
            "<details><summary>Top-10: main model vs reranker</summary><div class=\"cols\">"
            f"<div><h3>Main model (E07-first)</h3>{_rec_list(e07, bought, seen)}</div>"
            f"<div><h3>Reranker (E08)</h3>{_rec_list(e08, bought, seen, case.e07_pos)}</div></div>"
            '<p class="legend">\u2713 = bought in the test window \u00b7 \u2191 / \u2193 = rank in the reranker list '
            "vs the main model; new = not in the visitor's history.</p></details>")
    return DashboardData(
        subtitle=subtitle, provenance=provenance,
        recall=(pb["e07_recall"].mean(), pb["e08_recall"].mean()),
        ndcg=(pb["e07_ndcg"].mean(), pb["e08_ndcg"].mean()),
        hit_rate=summary["All test buyers"][1:], n_buyers=n_all,
        bootstrap={m: (r.mean, r.low, r.high) for m, r in boot.items()},
        recall_bands=[("7-day popularity", exp.recall["E04"]), ("E05", exp.recall["E05"])],
        ndcg_bands=[("global popularity", exp.ndcg["E01"])],
        segments=segments,
        no_history_note=("Percent in brackets = share of all test buyers. Without history the main model returns "
                         "7-day popularity, then static popularity; the "
                         "reranker is not applied (configs/ranker.yaml history_only). Upper bound "
                         f"{exp.ceiling:.4f} (validation split, where this segment scores {exp.ceiling_base:.4f})."),
        latency=lat, candidate_n=s.n,
        ladder=[("random (E00)", exp.recall["E00"]), ("global popularity (E01)", exp.recall["E01"]),
                ("7-day popularity (E04)", exp.recall["E04"]), ("co-visitation (E06)", exp.recall["E06"]),
                ("E05", exp.recall["E05"]), ("main model (E07-first)", pb["e07_recall"].mean())],
        recall_at_200=pb["e07_recall200"].mean(),
        card_html=card, card_title="One buyer: visitor 83600",
    )


if __name__ == "__main__":
    main()
