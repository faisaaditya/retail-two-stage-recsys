"""E06 and E07: co-visitation candidates (items viewed together in one session).

The co-visitation table is built once from the events of all visitors **before the evaluation window**
(validation: clean train; test: clean train + clean val), so no event at or
after pred_ts is used. Sessions are split with the same gap as the harness
(`session_gap_minutes`).

For each session: unique items, item weight = the highest event weight of that item in the session
(`weights`), and only the last `max_session_items` items are used. Every pair
(a, b) with a != b in the same session adds the weight of b to score(a -> b). With
`normalize=True`, the score is divided by sqrt(sessions(a) * sessions(b)) (cosine), so that very
popular items do not always win. For each item a the best `top_m` neighbours are kept.

Recommendations for a buyer: seeds = the `n_seeds` latest unique items in their history (the r-th seed
has weight 1/r); score(b) = sum of seed weight x score(seed -> b). A buyer without history
has no seeds, so the result equals the fill.

How to combine with the E05 echo list (`echo`):
  "none"        E06: co-visitation, then the fill
  "first"       E05 echo first (addtocart, then view), then co-visitation, then the fill
  "interleave"  echo and co-visitation alternating (echo first), then the fill
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import chain, zip_longest

import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender, _latest_first, _to_frame, _top_k, echo_lists

ECHO_MODES = ("none", "first", "interleave")


def sessionize(events: pd.DataFrame, gap_minutes: int) -> pd.Series:
    """Session number per row of `events` (original index order): a new session when the gap > gap_minutes."""
    ev = events.sort_values(["visitorid", "timestamp"], kind="stable")
    new = ev.groupby("visitorid")["timestamp"].diff().isna() | (ev["timestamp"].diff() > gap_minutes * 60_000)
    return new.cumsum().reindex(events.index).rename("session")


def build_covisitation(
    events: pd.DataFrame,
    gap_minutes: int,
    weights: dict[str, float],
    normalize: bool,
    max_session_items: int,
    top_m: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """item a -> (neighbours b, scores) in descending order, at most top_m neighbours."""
    ev = events[["visitorid", "itemid", "timestamp"]].copy()
    ev["w"] = events["event"].astype(str).map(weights).fillna(0.0).to_numpy()
    ev["session"] = sessionize(events, gap_minutes)
    per_item = (ev.groupby(["session", "itemid"], sort=False)
                .agg(w=("w", "max"), last=("timestamp", "max")).reset_index())
    per_item = per_item.sort_values(["session", "last"], ascending=[True, False], kind="stable")
    per_item = per_item[per_item.groupby("session").cumcount() < max_session_items]
    per_item = per_item[per_item.groupby("session")["itemid"].transform("size") >= 2]

    pairs = per_item[["session", "itemid"]].merge(
        per_item[["session", "itemid", "w"]], on="session", suffixes=("_a", "_b")
    )
    pairs = pairs[pairs["itemid_a"] != pairs["itemid_b"]]
    score = pairs.groupby(["itemid_a", "itemid_b"], sort=False)["w"].sum().rename("score").reset_index()
    if normalize:
        n_sessions = per_item.groupby("itemid").size()
        score["score"] /= np.sqrt(score["itemid_a"].map(n_sessions) * score["itemid_b"].map(n_sessions))
    score = score[score["score"] > 0].sort_values(["itemid_a", "score", "itemid_b"], ascending=[True, False, True])
    score = score[score.groupby("itemid_a").cumcount() < top_m]
    return {a: (g["itemid_b"].to_numpy(), g["score"].to_numpy()) for a, g in score.groupby("itemid_a", sort=False)}


def covisit_scores(history: pd.DataFrame, table: dict, n_seeds: int) -> dict[int, dict[int, list[float]]]:
    """Per visitor in the history: item -> [score, maximum raw score, number of seeds, best seed rank].

    score = sum of (raw score seed -> item) / seed rank; used to order the co-visitation items.
    """
    h = _latest_first(history).drop_duplicates(["visitorid", "itemid"])
    out = {}
    for v, g in h.groupby("visitorid", sort=False):
        scores: dict[int, list[float]] = {}
        for rank, seed in enumerate(g["itemid"].tolist()[:n_seeds], start=1):
            if seed in table:
                for b, s in zip(*table[seed], strict=False):
                    st = scores.get(int(b))
                    if st is None:
                        scores[int(b)] = [s / rank, s, 1, rank]
                    else:
                        st[0] += s / rank
                        st[1] = max(st[1], s)
                        st[2] += 1
        out[v] = scores
    return out


def covisit_lists(history: pd.DataFrame, table: dict, n_seeds: int) -> dict[int, list[int]]:
    """Per visitor in the history: co-visitation items, highest score first (ties: smaller itemid)."""
    return {v: [b for b, _ in sorted(sc.items(), key=lambda x: (-x[1][0], x[0]))]
            for v, sc in covisit_scores(history, table, n_seeds).items()}


def covisit_model(
    table: dict, n_seeds: int, echo: str, fill: Recommender, popularity: Sequence[int]
) -> Recommender:
    """E06 (`echo="none"`) or E07 (`"first"` / `"interleave"`).

    Remaining slots are filled from `fill`, then `popularity`.
    """
    if echo not in ECHO_MODES:
        raise ValueError(f"echo must be one of {ECHO_MODES}, got {echo!r}")
    ranking = list(popularity)

    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        cov = covisit_lists(history, table, n_seeds)
        ech = echo_lists(history) if echo != "none" else {}
        f = fill(requests, history, 2 * k).sort_values(["visitorid", "rank"])
        extra = f.groupby("visitorid")["itemid"].agg(list).to_dict()
        lists = {}
        for v in requests["visitorid"]:
            c, e = cov.get(v, []), ech.get(v, [])
            if echo == "interleave":
                head = [x for x in chain.from_iterable(zip_longest(e, c)) if x is not None]
            else:
                head = [*e, *c]
            lists[v] = _top_k(head, [*extra.get(v, []), *ranking], k)
        return _to_frame(lists)

    return recommend
