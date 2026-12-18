"""Offline evaluation harness: one prediction per buyer, history only from before the prediction time.

Rules (docs/DESIGN.md, Evaluation standard; PRD.md D1 to D3):

- Buyer = a visitor with at least one `transaction` in the evaluation window.
- Prediction time (`cutoff`):
  - "session" (main): the start of the session that holds the buyer's first purchase in
    the evaluation window. A new session starts when the gap between a visitor's events is
    longer than `session_gap_minutes` (configs/eval.yaml). The question: what is bought in this visit.
  - "purchase" (comparison only): the timestamp of that first purchase itself.
- Relevant items = every unique item the buyer bought in the evaluation window (D2).
- The model receives only the buyer's own events from before the prediction
  time (D1), from all windows the caller passes in. Labels are never
  sent to the model. Other data (for example popularity) is prepared by the caller from
  train or train + val, outside the harness.
- Segments: all buyers, new and returning buyers (returning = has events in
  `prior`, usually raw train + val), and the extra D3 report without heavy
  visitors (> max_events events in the evaluation window itself). Also buyers
  without and with history: without history = not a single event is sent
  to the model (events before the prediction time in `history`); with the
  "session" cutoff this means no event before the purchase session.

A model is a function `recommend(requests, history, k)`:
  requests  DataFrame [visitorid, pred_ts] (pred_ts = timestamp in ms)
  history   DataFrame of events (same columns as load_events), already filtered
  result    DataFrame [visitorid, itemid, rank], rank 1 = best
"""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from recsys.config import CONFIG_DIR, read_simple_yaml
from recsys.data.clean import load_max_events
from recsys.evaluation.metrics import average_precision_at_k, ndcg_at_k, recall_at_k

Recommender = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]
EVAL_CONFIG = CONFIG_DIR / "eval.yaml"
CUTOFFS = ("session", "purchase")


def _load_eval_int(name: str, path, low: int, high: int | None = None) -> int:
    """Read one integer from configs/eval.yaml; there is no default value in the code."""
    cfg = read_simple_yaml(path)
    if name not in cfg:
        raise KeyError(f"{name} is missing from {path}")
    value = cfg[name]
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} must be in [{low}, {high if high is not None else 'infinity'}], got {value}")
    return value


def load_session_gap_minutes(path=EVAL_CONFIG) -> int:
    """Session gap in minutes."""
    return _load_eval_int("session_gap_minutes", path, 1)


def load_long_tail_head_percent(path=EVAL_CONFIG) -> int:
    """Percentage of train purchases covered by head items (for long-tail share)."""
    return _load_eval_int("long_tail_head_percent", path, 1, 100)


def load_candidate_n(path=EVAL_CONFIG) -> int:
    """List length for candidate recall@N (AC6)."""
    return _load_eval_int("candidate_n", path, 1)


def session_start(events: pd.DataFrame, at: pd.Series, gap_minutes: int) -> pd.Series:
    """Start of the session that holds the timestamp `at[visitorid]`, for each visitor in `at`.

    Session = a run of one visitor's events with gaps <= gap_minutes. Other visitors'
    events and events after `at` do not affect the result.
    """
    gap_ms = gap_minutes * 60_000
    ts = events.loc[events["visitorid"].isin(at.index), ["visitorid", "timestamp"]]
    ts = ts.join(at.rename("at"), on="visitorid")
    ts = ts[ts["timestamp"] <= ts["at"]].drop_duplicates().sort_values(["visitorid", "timestamp"])
    new_session = ts.groupby("visitorid")["timestamp"].diff().isna() | (ts["timestamp"].diff() > gap_ms)
    starts = ts.loc[new_session]
    return starts.groupby("visitorid")["timestamp"].max().reindex(at.index).rename("session_start")


def _is_tx(events: pd.DataFrame) -> pd.Series:
    return events["event"].astype(str) == "transaction"


def make_targets(
    window: pd.DataFrame,
    history: pd.DataFrame | None = None,
    cutoff: str = "session",
    gap_minutes: int | None = None,
) -> pd.DataFrame:
    """One row per buyer: visitorid, first_purchase_ts, pred_ts, relevant (frozenset of unique items).

    For the "session" cutoff, sessions are built from the buyer's events in `history` and `window`
    (a session can start before the evaluation window). `gap_minutes` defaults to configs/eval.yaml.
    """
    if cutoff not in CUTOFFS:
        raise ValueError(f"cutoff must be one of {CUTOFFS}, got {cutoff!r}")
    tx = window[_is_tx(window)]
    if tx.empty:
        raise ValueError("the evaluation window has no transaction")
    grouped = tx.groupby("visitorid")
    first = grouped["timestamp"].min()
    if cutoff == "purchase":
        pred = first
    else:
        if gap_minutes is None:
            gap_minutes = load_session_gap_minutes()
        frames = [window] if history is None else [history, window]
        pred = session_start(pd.concat([f[["visitorid", "timestamp"]] for f in frames]), first, gap_minutes)
    return pd.DataFrame({
        "first_purchase_ts": first,
        "pred_ts": pred,
        "relevant": grouped["itemid"].agg(frozenset),
    }).reset_index()


def history_before(history: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Events of the target buyers with timestamp < their own pred_ts; other visitors' events are dropped."""
    merged = history.merge(targets[["visitorid", "pred_ts"]], on="visitorid", how="inner")
    keep = merged["timestamp"] < merged["pred_ts"]
    return merged.loc[keep, history.columns].sort_values("timestamp", kind="stable").reset_index(drop=True)


def _check_recs(recs: pd.DataFrame, targets: pd.DataFrame, k: int) -> pd.DataFrame:
    missing = {"visitorid", "itemid", "rank"} - set(recs.columns)
    if missing:
        raise ValueError(f"the recommendations have no column {sorted(missing)}")
    unknown = set(recs["visitorid"]) - set(targets["visitorid"])
    if unknown:
        raise ValueError(f"recommendations for {len(unknown)} visitors that were not requested")
    top = recs.sort_values(["visitorid", "rank"], kind="stable").groupby("visitorid").head(k)
    if top.duplicated(["visitorid", "itemid"]).any():
        raise ValueError("duplicate items in the top K of one visitor")
    return top


def score(recs: pd.DataFrame, targets: pd.DataFrame, k: int) -> pd.DataFrame:
    """Scores per buyer, plus the column `recommended` (top-K tuple) for metrics over all lists.

    Buyers without recommendations get 0.
    """
    top = _check_recs(recs, targets, k)
    lists = top.groupby("visitorid")["itemid"].agg(list)
    rows = []
    for v, rel in zip(targets["visitorid"], targets["relevant"], strict=False):
        rec = lists.get(v, [])
        rows.append({
            "visitorid": v,
            "n_relevant": len(rel),
            "n_recommended": len(rec),
            f"recall@{k}": recall_at_k(rec, rel, k),
            f"ndcg@{k}": ndcg_at_k(rec, rel, k),
            f"map@{k}": average_precision_at_k(rec, rel, k),
            "recommended": tuple(rec),
        })
    return pd.DataFrame(rows)


def add_segments(
    per_buyer: pd.DataFrame,
    window: pd.DataFrame,
    prior: pd.DataFrame,
    max_events: int,
    model_history: pd.DataFrame,
) -> pd.DataFrame:
    """Add segment columns.

    returning    has events in `prior`
    heavy        > max_events events in the evaluation window
    has_history  has events in `model_history` (the history sent to the model, already cut at the prediction time)
    """
    counts = window.groupby("visitorid").size()
    out = per_buyer.copy()
    out["returning"] = out["visitorid"].isin(prior["visitorid"].unique())
    out["heavy"] = out["visitorid"].map(counts).fillna(0).gt(max_events)
    out["has_history"] = out["visitorid"].isin(model_history["visitorid"].unique())
    return out


def segments(per_buyer: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Slices of per_buyer for each report segment."""
    return {
        "all": per_buyer,
        "new": per_buyer[~per_buyer["returning"]],
        "returning": per_buyer[per_buyer["returning"]],
        "all without heavy (D3)": per_buyer[~per_buyer["heavy"]],
        "without history": per_buyer[~per_buyer["has_history"]],
        "with history": per_buyer[per_buyer["has_history"]],
    }


def summarize(per_buyer: pd.DataFrame, k: int) -> pd.DataFrame:
    """Per-buyer mean for each segment (Recall@K, NDCG@K, MAP@K)."""
    rows = []
    for name, part in segments(per_buyer).items():
        rows.append({
            "segment": name,
            "buyers": len(part),
            f"recall@{k}": part[f"recall@{k}"].mean(),
            f"ndcg@{k}": part[f"ndcg@{k}"].mean(),
            f"map@{k}": part[f"map@{k}"].mean(),
            "no recommendation": int((part["n_recommended"] == 0).sum()),
        })
    return pd.DataFrame(rows).set_index("segment")


def evaluate(
    recommend: Recommender,
    window: pd.DataFrame,
    history: pd.DataFrame,
    prior: pd.DataFrame,
    k: int = 10,
    max_events: int | None = None,
    cutoff: str = "session",
    gap_minutes: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the model on every buyer in `window`; return (scores per buyer, summary per segment).

    window      events of the evaluation window (val or test); test is not cleaned (D3)
    history     every event the model may see (for example clean train + val + test); filtered per buyer
    prior       events before the evaluation window, for the new/returning segments (usually raw train + val)
    max_events  heavy-visitor threshold; defaults to configs/clean.yaml
    cutoff      "session" (main) or "purchase" (comparison only); see the module docstring
    gap_minutes session gap; defaults to configs/eval.yaml
    """
    if max_events is None:
        max_events = load_max_events()
    targets = make_targets(window, history, cutoff, gap_minutes)
    requests = targets[["visitorid", "pred_ts"]].copy()
    model_history = history_before(history, targets)
    recs = recommend(requests, model_history, k)
    per_buyer = add_segments(score(recs, targets, k), window, prior, max_events, model_history)
    return per_buyer, summarize(per_buyer, k)
