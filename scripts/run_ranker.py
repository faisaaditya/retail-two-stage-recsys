"""E08: ranker LightGBM LambdaRank di atas kandidat E07-first (docs/experiments.md, docs/DESIGN.md).

  python scripts/run_ranker.py val    putaran pertama: latih di jendela label train (2, 4, 6 jendela), banding di validation
  python scripts/run_ranker.py val2   putaran kedua: ranker hanya untuk pembeli dengan history, grid
                                      learning rate x minimal baris per daun x jumlah jendela; pilih menurut
                                      NDCG@10 semua pembeli (seri: Recall@10)
  python scripts/run_ranker.py test   latih ulang dengan jendela val ikut sebagai jendela label; test sekali

  --mlflow   catat run ke MLflow (recsys.tracking); di langkah test model E08 ikut disimpan sebagai artefak

Jendela label (R1-b): jendela 14 hari berurutan mundur dari awal validation. Untuk tiap jendela,
tabel co-visitation dan popularitas statis dibangun dari train bersih sebelum jendela, dan fitur
hanya memakai event sebelum pred_ts (features/build.py). Validation dan test memakai pengaturan
yang sama dengan E07 (scripts/run_covisit.py).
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

from run_covisit import SEGMENTS, UNIFORM, fmt, intent_weights, load_covisit_config  # noqa: E402

from recsys.candidates.baselines import item_popularity  # noqa: E402
from recsys.candidates.covisit import build_covisitation  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_category_history, load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.compare import paired_bootstrap  # noqa: E402
from recsys.evaluation.harness import (  # noqa: E402
    evaluate, history_before, load_candidate_n, load_session_gap_minutes, make_targets,
)
from recsys.features.build import FEATURES, FeatureContext, build_features, e07_first_model  # noqa: E402
from recsys.ranker.lgbm import (  # noqa: E402
    add_labels, keep_groups_with_positive, params_from_config, ranker_model, train_ranker,
)
from recsys.tracking import NullTracker, summary_metrics, tracker  # noqa: E402

DAY_MS = 86_400_000
K = 10
WINDOW_GRID = (2, 4, 6)  # jumlah jendela label yang dihitung berdampingan di validation
LR_GRID = (0.05, 0.02)  # putaran kedua (experiments.md, E08)
MIN_DATA_GRID = (50, 200)


class Setup:
    """Data bersama untuk semua jendela."""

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
        """Jendela label ke-j (1 = tepat sebelum validation), hanya grup dengan positif."""
        we = self.val_start - (j - 1) * window_days * DAY_MS
        ws = we - window_days * DAY_MS
        ts = self.ctrain["timestamp"]
        window, visible, fit = self.ctrain[(ts >= ws) & (ts < we)], self.ctrain[ts < we], self.ctrain[ts < ws]
        ctx = self.context(visible, fit, item_popularity(fit))
        lab, targets = self.labelled(window, visible, ctx)
        kept = keep_groups_with_positive(lab, history_only)
        print(f"  jendela {j}: {pd.Timestamp(ws, unit='ms').date()} s.d. {pd.Timestamp(we, unit='ms').date()}, "
              f"{len(targets):,} pembeli, {kept.groupby('visitorid').ngroups:,} dengan positif, {len(kept):,} baris")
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
    """Ranker E08 untuk test: jendela val + n_windows jendela train, test_boost_round ronde (configs/ranker.yaml)."""
    rounds = int(rc["test_boost_round"])
    if rounds < 1:
        raise SystemExit("test_boost_round di configs/ranker.yaml belum diisi (iterasi terbaik di validation)")
    nw = int(rc["n_windows"])
    print(f"Jendela label: val + {nw} jendela train, {rounds} ronde:")
    vs = s.eval_setup("val")
    val_lab, _ = s.labelled(vs["window"], vs["visible"], vs["ctx"])
    ho = bool(rc["history_only"])
    frames = [keep_groups_with_positive(val_lab, ho)] + [s.train_window(j, int(rc["window_days"]), ho)
                                                      for j in range(1, nw + 1)]
    return train_ranker(frames, params_from_config(rc), rounds)


def report(results: dict, reference: str) -> None:
    print("| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |")
    print("|---|---|---|---|---|---|")
    for name, (_, s) in results.items():
        for seg in SEGMENTS:
            r = s.loc[seg]
            print(f"| {name} | {seg} | {int(r['pembeli']):,} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} | "
                  f"{fmt(r['map@10'])} |")
    print(f"\nSelisih berpasangan terhadap {reference} (bootstrap, selang 95%):\n")
    print("| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |")
    print("|---|---|---|---|---|---|")
    ref = results[reference][0].set_index("visitorid")
    for name, (pb, _) in results.items():
        if name == reference:
            continue
        a = pb.set_index("visitorid")
        for seg_name, mask in (("semua", None), ("tanpa history", False), ("dengan history", True)):
            aa, bb = (a, ref) if mask is None else (a[a["has_history"] == mask], ref[ref["has_history"] == mask])
            for metric in ("recall@10", "ndcg@10"):
                r = paired_bootstrap(aa[metric], bb[metric])
                print(f"| {name} | {seg_name} | {metric} | {fmt(r.mean)} | [{fmt(r.low)}, {fmt(r.high)}] | "
                      f"{r.wins} / {r.losses} |")


def importance(booster) -> None:
    gain = pd.Series(booster.feature_importance("gain"), index=FEATURES)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    print("\n| Fitur | Porsi gain |\n|---|---|")
    for f, g in gain.items():
        print(f"| {f} | {fmt(g)} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["val", "val2", "test"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--mlflow", action="store_true", help="catat run ke MLflow (MLFLOW_TRACKING_URI)")
    args = ap.parse_args()
    with tracker(args.mlflow, f"run_ranker {args.step}", {"script": "run_ranker.py", "step": args.step}) as t:
        run_step(args, t)


def log_results(t: NullTracker, results: dict, booster=None) -> None:
    """Satu run anak MLflow per model: metrik K = 10 per segmen. Bila `booster` diberikan (langkah test),
    model E08 disimpan di run anak E08 sebagai artefak `model/e08_booster.txt` (format teks LightGBM)."""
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

    print(f"Fitur {args.step}:")
    lab, targets = s.labelled(ev["window"], ev["visible"], ctx)
    print(f"  {len(targets):,} pembeli, {len(lab):,} baris ({time.time() - t0:.0f} s)")
    e07 = evaluate(e07_first_model(ctx), ev["window"], ev["visible"], ev["prior"], k=K)
    results = {"E07-first": e07}

    if args.step == "val":
        grid = list(WINDOW_GRID)
        print("Jendela label train:")
        windows = [s.train_window(j, int(rc["window_days"])) for j in range(1, max(grid) + 1)]
        valid = [keep_groups_with_positive(lab)]
        boosters = {}
        for nw in grid:
            b = train_ranker(windows[:nw], params, int(rc["max_boost_round"]), valid, int(rc["early_stopping_rounds"]))
            name = f"E08 ({nw} jendela)"
            boosters[name] = b
            results[name] = evaluate(ranker_model(b, ctx, s.n, lab), ev["window"], ev["visible"], ev["prior"], k=K)
            print(f"  {name}: iterasi terbaik {b.best_iteration}, NDCG@10 grup berpositif "
                  f"{b.best_score['val']['ndcg@10']:.4f}")
        print()
        report(results, "E07-first")
        main_name = f"E08 ({int(rc['n_windows'])} jendela)"
        if main_name in boosters:
            print(f"\nPentingnya fitur, {main_name}:")
            importance(boosters[main_name])
    elif args.step == "val2":
        print("Jendela label train (hanya grup dengan history):")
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
                    rows.append((key, sm.loc["semua", "ndcg@10"], sm.loc["semua", "recall@10"],
                                 sm.loc["dengan history", "recall@10"], b.best_iteration))
        print("\n| Jendela | Learning rate | Min. baris per daun | Iterasi terbaik | NDCG@10 semua | Recall@10 semua "
              "| Recall@10 dengan history |\n|---|---|---|---|---|---|---|")
        e = e07[1]
        print(f"| E07-first | | | | {fmt(e.loc['semua', 'ndcg@10'])} | {fmt(e.loc['semua', 'recall@10'])} | "
              f"{fmt(e.loc['dengan history', 'recall@10'])} |")
        for (nw, lr, md), nd, rc10, rh, it in rows:
            print(f"| {nw} | {fmt(lr)} | {md} | {it} | {fmt(nd)} | {fmt(rc10)} | {fmt(rh)} |")
        best = max(rows, key=lambda r: (r[1], r[2]))
        (nw, lr, md), it = best[0], best[4]
        print(f"\nTerpilih (NDCG@10 semua, seri -> Recall@10): {nw} jendela, learning rate {lr}, "
              f"min. baris per daun {md}, iterasi terbaik {it}")
        print(f"Tulis ke configs/ranker.yaml: n_windows: {nw}, learning_rate: {lr}, min_data_in_leaf: {md}, "
              f"test_boost_round: {it}\n")
        name = f"E08b ({nw} jendela, lr {lr}, min {md})"
        results[name] = runs[best[0]][1]
        report(results, "E07-first")
        print(f"\nPentingnya fitur, {name}:")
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
    print(f"\n_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
