"""E08: LightGBM LambdaRank ranker on top of E07-first candidates (docs/experiments.md, docs/DESIGN.md).

  python scripts/run_ranker.py val    first round: train on train label windows (2, 4, 6 windows), compare on validation
  python scripts/run_ranker.py val2   second round: ranker only for buyers with history, grid of
                                      learning rate x minimum rows per leaf x number of windows; choose by
                                      NDCG@10 over all buyers (ties: Recall@10)
  python scripts/run_ranker.py test   retrain with the val window added as a label window; test once

  --mlflow   log the run to MLflow (recsys.tracking); in the test step the E08 model is saved as an artefact too

Label windows (R1-b): consecutive 14-day windows going back from the start of validation. For each window,
the co-visitation table and static popularity are built from clean train before the window, and the features
use only events before pred_ts (features/build.py). Validation and test use the same settings
as E07 (scripts/run_covisit.py).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_covisit import SEGMENTS, UNIFORM, intent_weights, load_covisit_config  # noqa: E402

from recsys.candidates.baselines import item_popularity  # noqa: E402
from recsys.candidates.covisit import build_covisitation  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_category_history, load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.compare import paired_bootstrap  # noqa: E402
from recsys.evaluation.harness import (  # noqa: E402
    evaluate,
    history_before,
    load_candidate_n,
    load_session_gap_minutes,
    make_targets,
)
from recsys.features.build import FEATURES, FeatureContext, build_features, e07_first_model  # noqa: E402
from recsys.formatting import fmt  # noqa: E402
from recsys.ranker.lgbm import (  # noqa: E402
    add_labels,
    keep_groups_with_positive,
    params_from_config,
    ranker_model,
    train_ranker,
)
from recsys.tracking import NullTracker, summary_metrics, tracker  # noqa: E402

DAY_MS = 86_400_000
K = 10
WINDOW_GRID = (2, 4, 6)  # numbers of label windows compared side by side on validation
LR_GRID = (0.05, 0.02)  # second round (experiments.md, E08)
MIN_DATA_GRID = (50, 200)


class Setup:
    """Data shared by all windows."""

    def __init__(self, raw_dir: Path):
        ev = load_events(raw_dir)
        cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
        self.train, self.val, self.test, self.bounds = temporal_split(ev, cfg["val_days"], cfg["test_days"])
        self.ctrain, self.cval, self.ctest = clean_split(self.train, self.val, self.test, load_max_events())
        self.categories = load_category_history(raw_dir)
        self.gap = load_session_gap_minutes()
        self.n = load_candidate_n()
        self.days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"]
        self.cc = load_covisit_config()
        self.static_train = item_popularity(self.ctrain)
        self.val_start = int(self.bounds.val_start.value // 1_000_000)  # ms

    def context(self, visible: pd.DataFrame, fit: pd.DataFrame, static) -> FeatureContext:
        cc = self.cc
        w = intent_weights(cc) if cc["intent_weights"] else UNIFORM
        table = build_covisitation(fit, gap_minutes=self.gap, weights=w, normalize=bool(cc["cosine"]),
                                   max_session_items=cc["max_session_items"], top_m=cc["top_m"])
        return FeatureContext(visible=visible, static=static, table=table, n_seeds=cc["n_seeds"],
                              recent_days=self.days, gap_minutes=self.gap, categories=self.categories)

    def labelled(self, window: pd.DataFrame, visible: pd.DataFrame, ctx: FeatureContext) -> tuple:
        targets = make_targets(window, visible, "session", self.gap)
        history = history_before(visible, targets)
        feats = build_features(targets[["visitorid", "pred_ts"]], history, ctx, self.n)
        return add_labels(feats, targets), targets

    def train_window(self, j: int, window_days: int, history_only: bool = False) -> pd.DataFrame:
        """Label window j (1 = right before validation), only groups with a positive."""
        we = self.val_start - (j - 1) * window_days * DAY_MS
        ws = we - window_days * DAY_MS
        ts = self.ctrain["timestamp"]
        window, visible, fit = self.ctrain[(ts >= ws) & (ts < we)], self.ctrain[ts < we], self.ctrain[ts < ws]
        ctx = self.context(visible, fit, item_popularity(fit))
        lab, targets = self.labelled(window, visible, ctx)
        kept = keep_groups_with_positive(lab, history_only)
        print(f"  window {j}: {pd.Timestamp(ws, unit='ms').date()} to {pd.Timestamp(we, unit='ms').date()}, "
              f"{len(targets):,} buyers, {kept.groupby('visitorid').ngroups:,} with a positive, {len(kept):,} rows")
        return kept

    def eval_setup(self, step: str) -> dict:
        if step == "val":
            visible = pd.concat([self.ctrain, self.cval])
            return dict(window=self.cval, visible=visible, prior=self.train,
                        ctx=self.context(visible, self.ctrain, self.static_train))
        visible = pd.concat([self.ctrain, self.cval, self.ctest])
        return dict(window=self.ctest, visible=visible, prior=pd.concat([self.train, self.val]),
                    ctx=self.context(visible, pd.concat([self.ctrain, self.cval]), self.static_train))


def final_booster(s: Setup, rc: dict):
    """E08 ranker for test: the val window + n_windows train windows, test_boost_round rounds (configs/ranker.yaml)."""
    rounds = int(rc["test_boost_round"])
    if rounds < 1:
        raise SystemExit("test_boost_round in configs/ranker.yaml is not set yet (best iteration on validation)")
    nw = int(rc["n_windows"])
    print(f"Label windows: val + {nw} train windows, {rounds} rounds:")
    vs = s.eval_setup("val")
    val_lab, _ = s.labelled(vs["window"], vs["visible"], vs["ctx"])
    ho = bool(rc["history_only"])
    frames = [keep_groups_with_positive(val_lab, ho)] + [s.train_window(j, int(rc["window_days"]), ho)
                                                      for j in range(1, nw + 1)]
    return train_ranker(frames, params_from_config(rc), rounds)


def report(results: dict, reference: str) -> None:
    print("| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |")
    print("|---|---|---|---|---|---|")
    for name, (_, s) in results.items():
        for seg in SEGMENTS:
            r = s.loc[seg]
            print(f"| {name} | {seg} | {int(r['buyers']):,} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} | "
                  f"{fmt(r['map@10'])} |")
    print(f"\nPaired difference against {reference} (bootstrap, 95% interval):\n")
    print("| Run | Segment | Metric | Difference | 95% interval | Wins / losses |")
    print("|---|---|---|---|---|---|")
    ref = results[reference][0].set_index("visitorid")
    for name, (pb, _) in results.items():
        if name == reference:
            continue
        a = pb.set_index("visitorid")
        for seg_name, mask in (("all", None), ("without history", False), ("with history", True)):
            aa, bb = (a, ref) if mask is None else (a[a["has_history"] == mask], ref[ref["has_history"] == mask])
            for metric in ("recall@10", "ndcg@10"):
                r = paired_bootstrap(aa[metric], bb[metric])
                print(f"| {name} | {seg_name} | {metric} | {fmt(r.mean)} | [{fmt(r.low)}, {fmt(r.high)}] | "
                      f"{r.wins} / {r.losses} |")


def importance(booster) -> None:
    gain = pd.Series(booster.feature_importance("gain"), index=FEATURES)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    print("\n| Feature | Gain share |\n|---|---|")
    for f, g in gain.items():
        print(f"| {f} | {fmt(g)} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["val", "val2", "test"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--mlflow", action="store_true", help="log the run to MLflow (MLFLOW_TRACKING_URI)")
    args = ap.parse_args()
    with tracker(args.mlflow, f"run_ranker {args.step}", {"script": "run_ranker.py", "step": args.step}) as t:
        run_step(args, t)


def log_results(t: NullTracker, results: dict, booster=None) -> None:
    """One MLflow child run per model: K = 10 metrics per segment. When `booster` is given (test step),
    the E08 model is saved in the E08 child run as the artefact `model/e08_booster.txt` (LightGBM text format)."""
    for name, (_, s) in results.items():
        with t.child(name):
            t.log_metrics(summary_metrics(s))
            if booster is not None and name == "E08" and t.enabled:
                with tempfile.TemporaryDirectory() as d:
                    path = Path(d) / "e08_booster.txt"
                    booster.save_model(str(path))
                    t.log_artifact(path, "model")


def run_step(args, t: NullTracker) -> None:
    t0 = time.time()
    rc = read_simple_yaml(CONFIG_DIR / "ranker.yaml")
    params = params_from_config(rc)
    s = Setup(args.raw_dir)
    ev = s.eval_setup("test" if args.step == "test" else "val")
    ctx = ev["ctx"]

    print(f"Features {args.step}:")
    lab, targets = s.labelled(ev["window"], ev["visible"], ctx)
    print(f"  {len(targets):,} buyers, {len(lab):,} rows ({time.time() - t0:.0f} s)")
    e07 = evaluate(e07_first_model(ctx), ev["window"], ev["visible"], ev["prior"], k=K)
    results = {"E07-first": e07}

    if args.step == "val":
        grid = list(WINDOW_GRID)
        print("Train label windows:")
        windows = [s.train_window(j, int(rc["window_days"])) for j in range(1, max(grid) + 1)]
        valid = [keep_groups_with_positive(lab)]
        boosters = {}
        for nw in grid:
            b = train_ranker(windows[:nw], params, int(rc["max_boost_round"]), valid, int(rc["early_stopping_rounds"]))
            name = f"E08 ({nw} windows)"
            boosters[name] = b
            results[name] = evaluate(ranker_model(b, ctx, s.n, lab), ev["window"], ev["visible"], ev["prior"], k=K)
            print(f"  {name}: best iteration {b.best_iteration}, NDCG@10 on groups with a positive "
                  f"{b.best_score['val']['ndcg@10']:.4f}")
        print()
        report(results, "E07-first")
        main_name = f"E08 ({int(rc['n_windows'])} windows)"
        if main_name in boosters:
            print(f"\nFeature importance, {main_name}:")
            importance(boosters[main_name])
    elif args.step == "val2":
        print("Train label windows (only groups with history):")
        windows = [s.train_window(j, int(rc["window_days"]), True) for j in range(1, max(WINDOW_GRID) + 1)]
        valid = [keep_groups_with_positive(lab, True)]
        rows, runs = [], {}
        for nw in WINDOW_GRID:
            for lr in LR_GRID:
                for md in MIN_DATA_GRID:
                    b = train_ranker(windows[:nw], params_from_config(rc, learning_rate=lr, min_data_in_leaf=md),
                                     int(rc["max_boost_round"]), valid, int(rc["early_stopping_rounds"]))
                    res = evaluate(ranker_model(b, ctx, s.n, lab, history_only=True), ev["window"], ev["visible"],
                                   ev["prior"], k=K)
                    key = (nw, lr, md)
                    runs[key] = (b, res)
                    sm = res[1]
                    rows.append((key, sm.loc["all", "ndcg@10"], sm.loc["all", "recall@10"],
                                 sm.loc["with history", "recall@10"], b.best_iteration))
        print("\n| Windows | Learning rate | Min. rows per leaf | Best iteration | NDCG@10 all | Recall@10 all "
              "| Recall@10 with history |\n|---|---|---|---|---|---|---|")
        e = e07[1]
        print(f"| E07-first | | | | {fmt(e.loc['all', 'ndcg@10'])} | {fmt(e.loc['all', 'recall@10'])} | "
              f"{fmt(e.loc['with history', 'recall@10'])} |")
        for (nw, lr, md), nd, rc10, rh, it in rows:
            print(f"| {nw} | {fmt(lr)} | {md} | {it} | {fmt(nd)} | {fmt(rc10)} | {fmt(rh)} |")
        best = max(rows, key=lambda r: (r[1], r[2]))
        (nw, lr, md), it = best[0], best[4]
        print(f"\nChosen (NDCG@10 all, ties -> Recall@10): {nw} windows, learning rate {lr}, "
              f"min. rows per leaf {md}, best iteration {it}")
        print(f"Write to configs/ranker.yaml: n_windows: {nw}, learning_rate: {lr}, min_data_in_leaf: {md}, "
              f"test_boost_round: {it}\n")
        name = f"E08b ({nw} windows, lr {lr}, min {md})"
        results[name] = runs[best[0]][1]
        report(results, "E07-first")
        print(f"\nFeature importance, {name}:")
        importance(runs[best[0]][0])
    else:
        b = final_booster(s, rc)
        ho = bool(rc["history_only"])
        results["E08"] = evaluate(ranker_model(b, ctx, s.n, lab, history_only=ho), ev["window"], ev["visible"],
                                  ev["prior"], k=K)
        print()
        report(results, "E07-first")
        importance(b)
    log_results(t, results, b if args.step == "test" else None)
    print(f"\n_Finished in {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
