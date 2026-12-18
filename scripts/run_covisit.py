"""E06 and E07: co-visitation candidates (docs/experiments.md).

  python scripts/run_covisit.py val    E06 grid on validation, print the chosen parameters; E07 with both merge modes
  python scripts/run_covisit.py test   E05, E06, E07 (both merge modes) on test with configs/covisit.yaml

  --mlflow   log the run to MLflow (recsys.tracking; needs requirements-mlflow.txt and an MLflow server)

The co-visitation table comes from events before the evaluation window: validation = clean train,
test = clean train + clean val. Fill = E04 (rolling popularity, configs/popularity.yaml).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.candidates.baselines import cart_echo, item_popularity  # noqa: E402
from recsys.candidates.covisit import build_covisitation, covisit_model  # noqa: E402
from recsys.candidates.recent import recent_popularity  # noqa: E402
from recsys.config import CONFIG_DIR, read_simple_yaml  # noqa: E402
from recsys.data.clean import clean_split, load_max_events  # noqa: E402
from recsys.data.load import load_events  # noqa: E402
from recsys.data.split import temporal_split  # noqa: E402
from recsys.evaluation.compare import paired_bootstrap  # noqa: E402
from recsys.evaluation.harness import evaluate, load_candidate_n, load_session_gap_minutes  # noqa: E402
from recsys.tracking import NullTracker, summary_metrics, tracker  # noqa: E402

K = 10
SEGMENTS = ["semua", "baru", "kembali", "semua tanpa berat (D3)", "tanpa history", "dengan history"]
UNIFORM = {"view": 1.0, "addtocart": 1.0, "transaction": 1.0}


def fmt(x: float) -> str:
    return f"{x:+.4f}".replace(".", ",") if x < 0 else f"{x:.4f}".replace(".", ",")


def load_covisit_config() -> dict[str, int]:
    cfg = read_simple_yaml(CONFIG_DIR / "covisit.yaml")
    keys = ["cosine", "intent_weights", "weight_view", "weight_addtocart", "weight_transaction",
            "n_seeds", "top_m", "max_session_items"]
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise KeyError(f"configs/covisit.yaml is missing {missing}")
    return cfg


def intent_weights(cfg: dict[str, int]) -> dict[str, float]:
    return {e: float(cfg[f"weight_{e}"]) for e in ("view", "addtocart", "transaction")}


def run(models: dict, window, history, prior, candidate_n: int) -> dict[str, tuple]:
    """nama -> (per_buyer K, ringkasan K, per_buyer N, ringkasan N)."""
    out = {}
    for name, model in models.items():
        pb, s = evaluate(model, window, history, prior, k=K)
        pb_n, s_n = evaluate(model, window, history, prior, k=candidate_n)
        out[name] = (pb, s, pb_n, s_n)
    return out


def print_results(results: dict, candidate_n: int) -> None:
    print(f"| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@{candidate_n} |")
    print("|---|---|---|---|---|---|---|")
    for name, (_, s, _, s_n) in results.items():
        for seg in SEGMENTS:
            r = s.loc[seg]
            print(f"| {name} | {seg} | {int(r['pembeli']):,} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} | "
                  f"{fmt(r['map@10'])} | {fmt(s_n.loc[seg, f'recall@{candidate_n}'])} |")


def print_bootstrap(results: dict, reference: str, candidate_n: int) -> None:
    print(f"\nSelisih berpasangan terhadap {reference} (bootstrap, selang 95%):\n")
    print("| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |")
    print("|---|---|---|---|---|---|")
    ref = results[reference]
    for name, res in results.items():
        if name == reference:
            continue
        for seg_name, seg_mask in (("semua", None), ("dengan history", "has_history")):
            for metric, idx in (("recall@10", 0), ("ndcg@10", 0), (f"recall@{candidate_n}", 2)):
                a = res[idx].set_index("visitorid")
                b = ref[idx].set_index("visitorid")
                if seg_mask:
                    a, b = a[a[seg_mask]], b[b[seg_mask]]
                r = paired_bootstrap(a[metric], b[metric])
                print(f"| {name} | {seg_name} | {metric} | {fmt(r.mean)} | [{fmt(r.low)}, {fmt(r.high)}] | "
                      f"{r.wins} / {r.losses} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["val", "test"])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--mlflow", action="store_true", help="log the run to MLflow (MLFLOW_TRACKING_URI)")
    args = ap.parse_args()
    with tracker(args.mlflow, f"run_covisit {args.step}", {"script": "run_covisit.py", "step": args.step}) as t:
        run_step(args, t)


def log_results(t: NullTracker, results: dict, candidate_n: int) -> None:
    """One MLflow child run per model: K = 10 metrics and candidate recall@N per segment."""
    for name, (_, s, _, s_n) in results.items():
        with t.child(name):
            t.log_metrics({**summary_metrics(s), **summary_metrics(s_n, [f"recall@{candidate_n}"])})


def run_step(args, t: NullTracker) -> None:
    t0 = time.time()
    ev = load_events(args.raw_dir)
    cfg = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, test, _ = temporal_split(ev, cfg["val_days"], cfg["test_days"])
    ctrain, cval, ctest = clean_split(train, val, test, load_max_events())
    static = item_popularity(ctrain)
    gap = load_session_gap_minutes()
    candidate_n = load_candidate_n()
    days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"] or None
    cc = load_covisit_config()

    if args.step == "val":
        window, history, prior, fit = cval, pd.concat([ctrain, cval]), train, ctrain
    else:
        window, history, prior, fit = ctest, pd.concat([ctrain, cval, ctest]), pd.concat([train, val]), pd.concat([ctrain, cval])
    fill = recent_popularity(history, days, static)
    fixed = dict(gap_minutes=gap, max_session_items=cc["max_session_items"], top_m=cc["top_m"])

    if args.step == "val":
        print("Grid E06 di validation:\n")
        grid = {}
        for cosine in (0, 1):
            for intent in (0, 1):
                w = intent_weights(cc) if intent else UNIFORM
                tab = build_covisitation(fit, weights=w, normalize=bool(cosine), **fixed)
                name = f"E06 ({'cosine' if cosine else 'mentah'}, {'intent' if intent else 'seragam'})"
                res = run({name: covisit_model(tab, cc["n_seeds"], "none", fill, static)}, window, history, prior,
                          candidate_n)
                grid[(cosine, intent)] = (res[name][3].loc["semua", f"recall@{candidate_n}"],
                                          res[name][1].loc["semua", "recall@10"], name, tab)
                print_results(res, candidate_n)
                print()
        best = max(grid, key=lambda g: grid[g][:2])
        print(f"Terpilih (candidate recall@{candidate_n} semua, seri -> Recall@10): {grid[best][2]}")
        print(f"Tulis ke configs/covisit.yaml: cosine: {best[0]}, intent_weights: {best[1]}\n")
        tab = grid[best][3]
    else:
        w = intent_weights(cc) if cc["intent_weights"] else UNIFORM
        tab = build_covisitation(fit, weights=w, normalize=bool(cc["cosine"]), **fixed)

    models = {
        "E05": cart_echo(static, fill=fill),
        "E06": covisit_model(tab, cc["n_seeds"], "none", fill, static),
        "E07-first": covisit_model(tab, cc["n_seeds"], "first", fill, static),
        "E07-interleave": covisit_model(tab, cc["n_seeds"], "interleave", fill, static),
    }
    print(f"E05 sampai E07 di {args.step} (tabel co-visitation: {len(tab):,} item punya tetangga):\n")
    results = run(models, window, history, prior, candidate_n)
    print_results(results, candidate_n)
    print_bootstrap(results, "E05", candidate_n)
    log_results(t, results, candidate_n)
    print(f"\n_Selesai dalam {time.time() - t0:.0f} s._")


if __name__ == "__main__":
    main()
