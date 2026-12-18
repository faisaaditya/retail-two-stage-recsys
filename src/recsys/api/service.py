"""Recommendation service for the API: E07-first (main model), E08 optional (`docs/DESIGN.md`, API format).

All artefacts are loaded once at startup (`load_service`):
- RetailRocket events, split and cleaned as in evaluation (temporal split, D3 cleaning for
  train and validation, test untouched), then joined into the visible events;
- the co-visitation table from clean train + val and E01 static popularity from clean train, exactly
  as in the test evaluation (`scripts/run_ranker.py`, `Setup.eval_setup("test")`; decision 2026-12-17), so
  the API lists match the offline lists whose numbers are in the README;
- item category history (E08 features);
- the E08 model from `data/models/e08_lgbm.txt` if present (made by `scripts/make_demo.py`).

The prediction time of every request = 1 ms after the last event in the data (`now_ms`). Buyer history =
their own events before that time. Unknown visitors get the E07-first list without
history (7-day popularity, then static popularity). The E08 ranker is used only for buyers with
history (E08 decision, `configs/ranker.yaml` history_only); other buyers still get E07-first.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.candidates.baselines import item_popularity
from recsys.candidates.covisit import build_covisitation
from recsys.config import CONFIG_DIR, read_simple_yaml
from recsys.data.clean import clean_split, load_max_events
from recsys.data.load import load_category_history, load_events
from recsys.data.split import temporal_split
from recsys.evaluation.harness import load_candidate_n, load_session_gap_minutes
from recsys.features.build import SOURCES, FeatureContext, build_features, candidates
from recsys.ranker.lgbm import rank_frame

SOURCE_NAMES = {code: name for name, code in SOURCES.items()}
HISTORY_COLUMNS = ["timestamp", "visitorid", "event", "itemid"]


@dataclass
class Recommendation:
    visitorid: int
    model: str  # "E07-first" or "E08"
    reranked: bool
    has_history: bool
    pred_ts: int
    items: list[dict]  # {"itemid", "rank", "source"}


class RecommenderService:
    """One read-only object per process; safe to call from several threads."""

    def __init__(self, ctx: FeatureContext, n: int, booster: lgb.Booster | None = None,
                 history_only: bool = True, now_ms: int | None = None):
        self.ctx = ctx
        self.n = n
        self.booster = booster
        self.history_only = history_only
        ev = ctx.visible[HISTORY_COLUMNS].sort_values(["visitorid", "timestamp"], kind="stable")
        self.events = ev.reset_index(drop=True)
        self._visitors = self.events["visitorid"].to_numpy()
        self.now_ms = int(now_ms if now_ms is not None else ctx.visible["timestamp"].max() + 1)

    @property
    def reranker_loaded(self) -> bool:
        return self.booster is not None

    def history(self, visitorid: int) -> pd.DataFrame:
        lo, hi = np.searchsorted(self._visitors, [visitorid, visitorid + 1])
        h = self.events.iloc[lo:hi]
        return h[h["timestamp"] < self.now_ms]

    def recommend(self, visitorid: int, k: int, rerank: bool = False) -> Recommendation:
        if not 1 <= k <= self.n:
            raise ValueError(f"k must be in [1, {self.n}], got {k}")
        if rerank and self.booster is None:
            raise RuntimeError("E08 model is not loaded")
        req = pd.DataFrame({"visitorid": [visitorid], "pred_ts": [self.now_ms]})
        hist = self.history(visitorid)
        has_history = len(hist) > 0
        use_ranker = rerank and (has_history or not self.history_only)
        if use_ranker:
            feats = build_features(req, hist, self.ctx, self.n)
            top = rank_frame(feats, self.booster, k, self.history_only)
            src = feats.set_index("itemid")["src"]
            items = [{"itemid": int(i), "rank": int(r), "source": SOURCE_NAMES[int(src.at[i])]}
                     for i, r in zip(top["itemid"], top["rank"], strict=False)]
        else:
            c = candidates(req, hist, self.ctx, k)
            items = [{"itemid": int(i), "rank": int(r), "source": SOURCE_NAMES[int(s)]}
                     for i, r, s in zip(c["itemid"], c["src_pos"], c["src"], strict=False)]
        return Recommendation(visitorid, "E08" if use_ranker else "E07-first", use_ranker, has_history,
                              self.now_ms, items)


def build_context(visible: pd.DataFrame, fit: pd.DataFrame, static, categories: pd.DataFrame) -> FeatureContext:
    """E07-first/E08 context with the chosen settings (configs/covisit.yaml, popularity.yaml, eval.yaml).

    `fit` = events for the co-visitation table; `static` = E01 static popularity order.
    """
    cc = read_simple_yaml(CONFIG_DIR / "covisit.yaml")
    events = ("view", "addtocart", "transaction")
    weights = ({e: float(cc[f"weight_{e}"]) for e in events} if cc["intent_weights"] else dict.fromkeys(events, 1.0))
    gap = load_session_gap_minutes()
    table = build_covisitation(fit, gap_minutes=gap, weights=weights, normalize=bool(cc["cosine"]),
                               max_session_items=cc["max_session_items"], top_m=cc["top_m"])
    days = read_simple_yaml(CONFIG_DIR / "popularity.yaml")["recent_days"]
    return FeatureContext(visible=visible, static=static, table=table, n_seeds=cc["n_seeds"],
                          recent_days=days, gap_minutes=gap, categories=categories)


def load_service(raw_dir: Path, model_path: Path | None = None) -> RecommenderService:
    """Load the raw data and (if present) the E08 model; called once when the API starts."""
    ev = load_events(raw_dir)
    split = read_simple_yaml(CONFIG_DIR / "split.yaml")
    train, val, test, _ = temporal_split(ev, split["val_days"], split["test_days"])
    ctrain, cval, ctest = clean_split(train, val, test, load_max_events())
    visible = pd.concat([ctrain, cval, ctest], ignore_index=True)
    ctx = build_context(visible, pd.concat([ctrain, cval]), item_popularity(ctrain), load_category_history(raw_dir))
    booster = lgb.Booster(model_file=str(model_path)) if model_path and Path(model_path).is_file() else None
    history_only = bool(read_simple_yaml(CONFIG_DIR / "ranker.yaml").get("history_only", 1))
    return RecommenderService(ctx, load_candidate_n(), booster, history_only)
