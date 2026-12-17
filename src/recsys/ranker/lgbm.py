"""Ranker E08: LightGBM LambdaRank di atas kandidat E07-first (`docs/DESIGN.md`, Rancangan ranker).

Label = kandidat yang dibeli pembeli di jendela labelnya (D2). Satu grup = satu permintaan
(jendela, pembeli). Grup tanpa positif di daftar kandidat tidak memberi sinyal untuk loss
ranking, jadi dibuang dari data latih (tetap dievaluasi lewat harness).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.candidates.baselines import Recommender
from recsys.features.build import FEATURES, FeatureContext, build_features


def add_labels(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Kolom `label` (1 = item dibeli di jendela label) berdasarkan `targets` dari harness."""
    rel = set((v, i) for v, items in zip(targets["visitorid"], targets["relevant"]) for i in items)
    out = features.copy()
    out["label"] = [int((v, i) in rel) for v, i in zip(out["visitorid"], out["itemid"])]
    return out


def keep_groups_with_positive(labelled: pd.DataFrame, history_only: bool = False) -> pd.DataFrame:
    """Grup dengan minimal satu positif; dengan `history_only`, juga hanya pembeli dengan history."""
    has_pos = labelled.groupby(["visitorid", "pred_ts"], sort=False)["label"].transform("max") > 0
    if history_only:
        has_pos &= labelled["u_has_history"] > 0
    return labelled[has_pos]


def to_dataset(frames: list[pd.DataFrame], reference: lgb.Dataset | None = None) -> lgb.Dataset:
    """Gabung frame berlabel (satu per jendela); baris satu grup harus berurutan (seperti keluaran build_features)."""
    x, y, groups = [], [], []
    for f in frames:
        x.append(f[FEATURES].to_numpy())
        y.append(f["label"].to_numpy())
        groups.append(f.groupby(["visitorid", "pred_ts"], sort=False).size().to_numpy())
    return lgb.Dataset(np.vstack(x), np.concatenate(y), group=np.concatenate(groups),
                       feature_name=FEATURES, reference=reference, free_raw_data=False)


def params_from_config(cfg: dict, **override) -> dict:
    cfg = {**cfg, **override}
    return {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10],
        "learning_rate": cfg["learning_rate"], "num_leaves": cfg["num_leaves"],
        "min_data_in_leaf": int(cfg["min_data_in_leaf"]), "seed": cfg["seed"],
        "deterministic": True, "force_row_wise": True, "verbose": -1,
    }


def train_ranker(
    train_frames: list[pd.DataFrame], params: dict, rounds: int,
    valid_frames: list[pd.DataFrame] | None = None, early_stopping_rounds: int | None = None,
) -> lgb.Booster:
    train_set = to_dataset(train_frames)
    kwargs = {}
    if valid_frames:
        kwargs["valid_sets"] = [to_dataset(valid_frames, reference=train_set)]
        kwargs["valid_names"] = ["val"]
        if early_stopping_rounds:
            kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
    return lgb.train(params, train_set, num_boost_round=rounds, **kwargs)


def rank_frame(features: pd.DataFrame, booster: lgb.Booster, k: int, history_only: bool = False) -> pd.DataFrame:
    """Top-k per permintaan menurut skor ranker; seri dipecah dengan posisi di E07-first.

    Dengan `history_only`, pembeli tanpa history tetap memakai urutan E07-first (putaran kedua E08).
    """
    f = features[["visitorid", "itemid", "src_pos"]].copy()
    score = booster.predict(features[FEATURES].to_numpy(), num_iteration=booster.best_iteration or None)
    if history_only:
        score = np.where(features["u_has_history"].to_numpy() > 0, score, 0.0)
    f["score"] = score
    f = f.sort_values(["visitorid", "score", "src_pos"], ascending=[True, False, True], kind="stable")
    f["rank"] = f.groupby("visitorid").cumcount() + 1
    return f.loc[f["rank"] <= k, ["visitorid", "itemid", "rank"]]


def ranker_model(booster: lgb.Booster, ctx: FeatureContext, n: int,
                 features: pd.DataFrame | None = None, history_only: bool = False) -> Recommender:
    """Recommender harness: kandidat E07-first sepanjang n, diurutkan ulang oleh ranker.

    `features` boleh diisi frame yang sudah dihitung untuk permintaan yang sama (hemat waktu).
    """
    def recommend(requests: pd.DataFrame, history: pd.DataFrame, k: int) -> pd.DataFrame:
        f = features if features is not None else build_features(requests, history, ctx, n)
        f = f[f["visitorid"].isin(requests["visitorid"])]
        return rank_frame(f, booster, k, history_only)
    return recommend
