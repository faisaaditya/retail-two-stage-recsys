"""Kandidat E07-first dan fitur ranker E08 (`docs/DESIGN.md`, Rancangan ranker).

Satu baris per (permintaan, kandidat). Kandidat = daftar E07-first sepanjang n: echo E05
(addtocart lalu view), lalu co-visitation, lalu isian E04 (popularitas bergulir), lalu
popularitas statis E01. Urutannya sama persis dengan `covisit_model(..., "first", ...)`.

Aturan kebocoran (AC7):
- `history` = event pembeli sendiri dengan timestamp < pred_ts (harness, D1).
- `FeatureContext.visible` = event semua visitor yang boleh terlihat; untuk tiap permintaan
  hanya event dengan timestamp < pred_ts yang dipakai (aturan 2026-12-17).
- Tabel co-visitation dan popularitas statis dibangun pemanggil dari event sebelum jendela
  label, sama seperti E07.
- Kategori per waktu: catatan dengan timestamp < pred_ts (`features.category`, R2-a).
Tes: `tests/test_features.py` (menambah event pada atau sesudah pred_ts tidak mengubah fitur).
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
WINDOW_CACHE = 4  # jumlah pred_ts terakhir yang statistik 7 harinya disimpan (opsi A, docs/latency.md)
SOURCES = {"echo": 0, "covisit": 1, "recent": 2, "static": 3}

FEATURES = [
    # permintaan / pembeli
    "u_views", "u_carts", "u_buys", "u_has_history", "u_hours_since_last", "u_sessions",
    # pembeli x item
    "ui_views", "ui_carts", "ui_buys", "ui_hours_since_last", "ui_echo_pos",
    # co-visitation
    "cv_score", "cv_max", "cv_seeds", "cv_best_seed",
    # item global sebelum pred_ts
    "i_buyers_7d", "i_viewers_7d", "i_carts_7d", "i_views_7d", "i_conv_7d", "i_static_rank", "i_age_hours",
    # kategori per waktu
    "c_known", "c_same_as_latest", "c_user_events", "c_buys_7d",
    # sumber kandidat
    "src", "src_pos",
]


@dataclass(frozen=True)
class _WindowStats:
    """Hitungan per kode item di [pred_ts - recent_days, pred_ts), plus transaksi per kategori pada pred_ts."""

    buyers: np.ndarray
    viewers: np.ndarray
    carts: np.ndarray
    views: np.ndarray
    cat_buys: pd.Series  # categoryid -> jumlah event transaksi (tanpa NO_CATEGORY)


@dataclass
class FeatureContext:
    """Data di luar history pembeli yang boleh dipakai untuk satu jendela label atau evaluasi."""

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
        """Statistik item 7 hari sebelum pred_ts; hanya bergantung pada pred_ts, jadi disimpan (opsi A)."""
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
    """Kandidat E07-first: visitorid, pred_ts, itemid, src_pos (1 = teratas), src (kode SOURCES)."""
    echo = echo_lists(history)
    cov = covisit_scores(history, ctx.table, ctx.n_seeds)
    f = ctx.fill(requests, history, 2 * n).sort_values(["visitorid", "rank"])
    extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
    rows = []
    for v, t in zip(requests["visitorid"], requests["pred_ts"]):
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
    out["ui_echo_pos"] = [pos.get((v, i), np.nan) for v, i in zip(out["visitorid"], out["itemid"])]
    return out.drop(columns=["last", "ui_last"])


def _covisit_features(cands: pd.DataFrame, history: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
    cov = covisit_scores(history, ctx.table, ctx.n_seeds)
    st = np.full((len(cands), 4), np.nan)
    for r, (v, i) in enumerate(zip(cands["visitorid"], cands["itemid"])):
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
    """Hitungan item 7 hari, umur item, dan fitur kategori; semuanya dari event dengan timestamp < pred_ts.

    Statistik yang hanya bergantung pada pred_ts diambil dari `ctx.window_stats` (disimpan per pred_ts).
    """
    n = len(cands)
    buyers, viewers, carts, views = (np.zeros(n) for _ in range(4))
    cand_code = ctx.codes(cands["itemid"].to_numpy())
    cat_rows = []  # (visitorid, pred_ts, cat, c_buys_7d) untuk popularitas kategori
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
    out["i_age_hours"] = np.where(age > 0, age, np.nan)  # pertama terlihat pada/sesudah pred_ts: belum dikenal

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
    """Kandidat E07-first plus semua kolom `FEATURES` (float), satu baris per (permintaan, kandidat)."""
    cands = candidates(requests, history, ctx, n)
    out = _request_features(cands, history, ctx.gap_minutes)
    out = _covisit_features(out, history, ctx)
    out = _item_and_category_features(out, history, ctx)
    out[FEATURES] = out[FEATURES].astype("float64")
    return out[["visitorid", "pred_ts", "itemid", *FEATURES]].reset_index(drop=True)


def e07_first_model(ctx: FeatureContext) -> Recommender:
    """E07-first lewat `candidates` (untuk memastikan urutannya sama dengan `covisit_model`)."""
    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        c = candidates(requests, history, ctx, k)
        return c.rename(columns={"src_pos": "rank"})[["visitorid", "itemid", "rank"]]
    return recommend
