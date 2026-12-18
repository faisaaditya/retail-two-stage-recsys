"""E07-first candidates and E08 ranker features (`docs/DESIGN.md`, ranker design).

One row per (request, candidate). Candidates = the E07-first list of length n: E05 echo
(addtocart then view), then co-visitation, then the E04 fill (rolling popularity), then
E01 static popularity. The order is exactly the same as `covisit_model(..., "first", ...)`.

Leakage rules (AC7):
- `history` = the buyer's own events with timestamp < pred_ts (harness, D1).
- `FeatureContext.visible` = the events of all visitors that may be visible; for each request
  only events with timestamp < pred_ts are used (rule of 2026-12-17).
- The co-visitation table and static popularity are built by the caller from events before the
  label window, the same as E07.
- Point-in-time categories: records with timestamp < pred_ts (`features.category`, R2-a).
Tests: `tests/test_features.py` (adding events at or after pred_ts does not change the features).
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender, echo_lists
from recsys.candidates.covisit import covisit_scores, sessionize
from recsys.candidates.recent import DAY_MS, _Stream, recent_popularity
from recsys.features.category import NO_CATEGORY, CategoryIndex

HOUR_MS = 3_600_000
WINDOW_CACHE = 4  # number of recent pred_ts whose 7-day statistics are cached (option A, docs/latency.md)
SOURCES = {"echo": 0, "covisit": 1, "recent": 2, "static": 3}

FEATURES = [
    # request / buyer
    "u_views", "u_carts", "u_buys", "u_has_history", "u_hours_since_last", "u_sessions",
    # buyer x item
    "ui_views", "ui_carts", "ui_buys", "ui_hours_since_last", "ui_echo_pos",
    # co-visitation
    "cv_score", "cv_max", "cv_seeds", "cv_best_seed",
    # global item stats before pred_ts
    "i_buyers_7d", "i_viewers_7d", "i_carts_7d", "i_views_7d", "i_conv_7d", "i_static_rank", "i_age_hours",
    # point-in-time category
    "c_known", "c_same_as_latest", "c_user_events", "c_buys_7d",
    # candidate source
    "src", "src_pos",
]


@dataclass(frozen=True)
class _WindowStats:
    """Counts per item code in [pred_ts - recent_days, pred_ts), plus transactions per category at pred_ts."""

    buyers: np.ndarray
    viewers: np.ndarray
    carts: np.ndarray
    views: np.ndarray
    cat_buys: pd.Series  # categoryid -> number of transaction events (excluding NO_CATEGORY)


@dataclass
class FeatureContext:
    """Data outside the buyer history that may be used for one label or evaluation window."""

    visible: pd.DataFrame
    static: Sequence[int]
    table: dict
    n_seeds: int
    recent_days: int
    gap_minutes: int
    categories: pd.DataFrame

    def __post_init__(self) -> None:
        ev = self.visible
        items = np.sort(ev["itemid"].unique())
        self.items = items
        self.code = pd.Series(np.arange(len(items)), index=items)
        etype = ev["event"].astype(str)
        self.streams = {e: _Stream(ev[etype == e], len(items), self.code)
                        for e in ("transaction", "addtocart", "view")}
        self.first_seen = ev.groupby("itemid")["timestamp"].min().reindex(items).to_numpy()
        self.static = list(self.static)
        self.static_rank = pd.Series(np.arange(1, len(self.static) + 1), index=self.static)
        self.fill = recent_popularity(ev, self.recent_days, self.static)
        self.category_index = CategoryIndex(self.categories)
        self._windows: OrderedDict[int, _WindowStats] = OrderedDict()
        self._lock = threading.Lock()

    def window_stats(self, pred_ts: int) -> _WindowStats:
        """Item statistics for the 7 days before pred_ts; they depend only on pred_ts, so they are cached (option A)."""
        with self._lock:
            w = self._windows.get(pred_ts)
            if w is None:
                w = _window_stats(self, pred_ts)
                self._windows[pred_ts] = w
                if len(self._windows) > WINDOW_CACHE:
                    self._windows.popitem(last=False)
            else:
                self._windows.move_to_end(pred_ts)
            return w

    def codes(self, itemid: np.ndarray) -> np.ndarray:
        return self.code.reindex(itemid).fillna(-1).astype("int64").to_numpy()


def candidates(requests: pd.DataFrame, history: pd.DataFrame, ctx: FeatureContext, n: int) -> pd.DataFrame:
    """E07-first candidates: visitorid, pred_ts, itemid, src_pos (1 = top), src (SOURCES code)."""
    echo = echo_lists(history)
    cov = covisit_scores(history, ctx.table, ctx.n_seeds)
    f = ctx.fill(requests, history, 2 * n).sort_values(["visitorid", "rank"])
    extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
    rows = []
    for v, t in zip(requests["visitorid"], requests["pred_ts"], strict=False):
        c = [b for b, _ in sorted(cov.get(v, {}).items(), key=lambda x: (-x[1][0], x[0]))]
        seen: set[int] = set()
        for src, lst in ((0, echo.get(v, [])), (1, c), (2, extra.get(v, [])), (3, ctx.static)):
            for item in lst:
                if len(seen) == n:
                    break
                if item not in seen:
                    seen.add(item)
                    rows.append((v, int(t), int(item), len(seen), src))
    return pd.DataFrame(rows, columns=["visitorid", "pred_ts", "itemid", "src_pos", "src"])


def _request_features(cands: pd.DataFrame, history: pd.DataFrame, gap_minutes: int) -> pd.DataFrame:
    etype = history["event"].astype(str)
    g = history.assign(view=etype == "view", cart=etype == "addtocart", buy=etype == "transaction")
    per_user = g.groupby("visitorid").agg(u_views=("view", "sum"), u_carts=("cart", "sum"),
                                         u_buys=("buy", "sum"), last=("timestamp", "max"))
    per_user["u_sessions"] = (sessionize(history, gap_minutes).groupby(history["visitorid"]).nunique()
                              if len(history) else pd.Series(dtype="int64"))
    per_item = g.groupby(["visitorid", "itemid"]).agg(ui_views=("view", "sum"), ui_carts=("cart", "sum"),
                                                       ui_buys=("buy", "sum"), ui_last=("timestamp", "max"))
    out = cands.join(per_user, on="visitorid").join(per_item, on=["visitorid", "itemid"])
    out["u_has_history"] = out["last"].notna().astype("int8")
    out["u_hours_since_last"] = (out["pred_ts"] - out["last"]) / HOUR_MS
    out["ui_hours_since_last"] = (out["pred_ts"] - out["ui_last"]) / HOUR_MS
    for c in ("u_views", "u_carts", "u_buys", "u_sessions", "ui_views", "ui_carts", "ui_buys"):
        out[c] = out[c].fillna(0)
    echo = echo_lists(history)
    pos = {(v, item): i for v, lst in echo.items() for i, item in enumerate(lst, start=1)}
    out["ui_echo_pos"] = [pos.get((v, i), np.nan) for v, i in zip(out["visitorid"], out["itemid"], strict=False)]
    return out.drop(columns=["last", "ui_last"])


def _covisit_features(cands: pd.DataFrame, history: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
    cov = covisit_scores(history, ctx.table, ctx.n_seeds)
    st = np.full((len(cands), 4), np.nan)
    for r, (v, i) in enumerate(zip(cands["visitorid"], cands["itemid"], strict=False)):
        s = cov.get(v, {}).get(i)
        if s is not None:
            st[r] = s
    out = cands.copy()
    out[["cv_score", "cv_max", "cv_seeds", "cv_best_seed"]] = st
    out[["cv_score", "cv_max", "cv_seeds"]] = out[["cv_score", "cv_max", "cv_seeds"]].fillna(0)
    return out


def _window_stats(ctx: FeatureContext, t: int) -> _WindowStats:
    lo = t - ctx.recent_days * DAY_MS
    tx, cart, view = (ctx.streams[e] for e in ("transaction", "addtocart", "view"))
    s_tx, s_cart, s_view = tx.window(lo, t), cart.window(lo, t), view.window(lo, t)
    items = ctx.items[tx.item[s_tx]]
    cats = ctx.category_index.at(items, np.full(len(items), t, dtype="int64"))
    cat_buys = pd.Series(cats[cats != NO_CATEGORY], dtype="int64").value_counts()
    return _WindowStats(tx.unique_visitor_counts(s_tx), view.unique_visitor_counts(s_view),
                        cart.counts(s_cart), view.counts(s_view), cat_buys)


def _item_and_category_features(cands: pd.DataFrame, history: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
    """7-day item counts, item age and category features; all from events with timestamp < pred_ts.

    Statistics that depend only on pred_ts come from `ctx.window_stats` (cached per pred_ts).
    """
    n = len(cands)
    buyers, viewers, carts, views = (np.zeros(n) for _ in range(4))
    cand_code = ctx.codes(cands["itemid"].to_numpy())
    cat_rows = []  # (visitorid, pred_ts, cat, c_buys_7d) for category popularity
    req_index = cands.groupby(["visitorid", "pred_ts"], sort=False).indices
    for (v, t), idx in req_index.items():
        t = int(t)
        w = ctx.window_stats(t)
        code = cand_code[idx]
        ok = code >= 0
        for arr, counts in ((buyers, w.buyers), (viewers, w.viewers), (carts, w.carts), (views, w.views)):
            arr[idx[ok]] = counts[code[ok]]
        cat_rows.append(pd.DataFrame({"visitorid": v, "pred_ts": t, "cat": w.cat_buys.index.to_numpy(dtype="int64"),
                                      "c_buys_7d": w.cat_buys.to_numpy()}))
    out = cands.copy()
    out["i_buyers_7d"], out["i_viewers_7d"], out["i_carts_7d"], out["i_views_7d"] = buyers, viewers, carts, views
    out["i_conv_7d"] = np.where(viewers > 0, buyers / np.maximum(viewers, 1), np.nan)
    out["i_static_rank"] = out["itemid"].map(ctx.static_rank).astype("float64")
    first = np.where(cand_code >= 0, ctx.first_seen[np.maximum(cand_code, 0)], np.nan)
    age = (out["pred_ts"].to_numpy() - first) / HOUR_MS
    out["i_age_hours"] = np.where(age > 0, age, np.nan)  # first seen at/after pred_ts: not known yet

    cat_at = ctx.category_index.at
    out["cat"] = cat_at(out["itemid"].to_numpy(), out["pred_ts"].to_numpy())
    out["c_known"] = (out["cat"] != NO_CATEGORY).astype("int8")
    h = history.merge(cands[["visitorid", "pred_ts"]].drop_duplicates(), on="visitorid")
    h["cat"] = cat_at(h["itemid"].to_numpy(), h["pred_ts"].to_numpy())
    latest = h.sort_values("timestamp", kind="stable").drop_duplicates(["visitorid", "pred_ts"], keep="last")
    latest_cat = latest.set_index(["visitorid", "pred_ts"])["cat"].rename("latest_cat")
    user_cat = (h[h["cat"] != NO_CATEGORY].groupby(["visitorid", "pred_ts", "cat"]).size().rename("c_user_events"))
    cat_buys = (pd.concat(cat_rows, ignore_index=True) if cat_rows
                else pd.DataFrame(columns=["visitorid", "pred_ts", "cat", "c_buys_7d"]))
    cat_buys = cat_buys.set_index(["visitorid", "pred_ts", "cat"])["c_buys_7d"]
    out = out.join(latest_cat, on=["visitorid", "pred_ts"]).join(user_cat, on=["visitorid", "pred_ts", "cat"])
    out = out.join(cat_buys, on=["visitorid", "pred_ts", "cat"])
    known = (out["cat"] != NO_CATEGORY) & out["latest_cat"].notna() & (out["latest_cat"] != NO_CATEGORY)
    out["c_same_as_latest"] = np.where(known, (out["cat"] == out["latest_cat"]).astype(float), np.nan)
    out[["c_user_events", "c_buys_7d"]] = out[["c_user_events", "c_buys_7d"]].fillna(0)
    out.loc[out["cat"] == NO_CATEGORY, ["c_user_events", "c_buys_7d"]] = np.nan
    return out.drop(columns=["cat", "latest_cat"])


def build_features(requests: pd.DataFrame, history: pd.DataFrame, ctx: FeatureContext, n: int) -> pd.DataFrame:
    """E07-first candidates plus all `FEATURES` columns (float), one row per (request, candidate)."""
    cands = candidates(requests, history, ctx, n)
    out = _request_features(cands, history, ctx.gap_minutes)
    out = _covisit_features(out, history, ctx)
    out = _item_and_category_features(out, history, ctx)
    out[FEATURES] = out[FEATURES].astype("float64")
    return out[["visitorid", "pred_ts", "itemid", *FEATURES]].reset_index(drop=True)


def e07_first_model(ctx: FeatureContext) -> Recommender:
    """E07-first via `candidates` (to check that the order matches `covisit_model`)."""
    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        c = candidates(requests, history, ctx, k)
        return c.rename(columns={"src_pos": "rank"})[["visitorid", "itemid", "rank"]]
    return recommend
