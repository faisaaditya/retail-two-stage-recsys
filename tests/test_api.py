"""API tests (recsys.api) on synthetic data: /health, /recommend E07-first and E08, bad input."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recsys.api.app import create_app
from recsys.api.service import load_service
from recsys.features.build import FEATURES, build_features, candidates
from recsys.ranker.lgbm import rank_frame

UNKNOWN = 10**9  # a visitorid that is not in the synthetic data


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """Small LambdaRank booster on random features: enough to test the E08 path, not its quality."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(FEATURES)))
    y = (x[:, 0] > 1).astype(int)
    params = {"objective": "lambdarank", "min_data_in_leaf": 5, "verbose": -1, "deterministic": True,
              "force_row_wise": True, "seed": 42}
    b = lgb.train(params, lgb.Dataset(x, y, group=[20] * 20, feature_name=FEATURES), num_boost_round=5)
    path = tmp_path_factory.mktemp("models") / "e08.txt"
    b.save_model(str(path))
    return path


@pytest.fixture(scope="module")
def service(raw_dir, model_path):
    return load_service(raw_dir, model_path)


@pytest.fixture(scope="module")
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


@pytest.fixture(scope="module")
def known(service):
    """The visitor with the most history in the synthetic data."""
    return int(service.events["visitorid"].value_counts().idxmax())


def request(service, v):
    return pd.DataFrame({"visitorid": [v], "pred_ts": [service.now_ms]})


def test_health(client, service):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["reranker_loaded"] is True
    assert body["candidate_n"] == service.n and body["items"] > 0


def test_default_is_e07_first_and_matches_offline_candidates(client, service, known):
    body = client.get("/recommend", params={"visitorid": known}).json()
    assert body["model"] == "E07-first" and body["reranked"] is False and body["has_history"] is True
    assert [i["rank"] for i in body["items"]] == list(range(1, 11))
    expected = candidates(request(service, known), service.history(known), service.ctx, 10)
    assert [i["itemid"] for i in body["items"]] == expected["itemid"].tolist()
    assert body["items"][0]["source"] == "echo"  # buyer with history: the items they viewed come first


def test_rerank_uses_e08_for_buyer_with_history(client, service, known):
    body = client.get("/recommend", params={"visitorid": known, "k": 5, "rerank": True}).json()
    assert body["model"] == "E08" and body["reranked"] is True
    feats = build_features(request(service, known), service.history(known), service.ctx, service.n)
    expected = rank_frame(feats, service.booster, 5, history_only=True)
    assert [i["itemid"] for i in body["items"]] == expected["itemid"].tolist()
    assert set(i["itemid"] for i in body["items"]) <= set(feats["itemid"])


def test_unknown_visitor_gets_popularity_and_no_rerank(client, service):
    body = client.get("/recommend", params={"visitorid": UNKNOWN, "rerank": True}).json()
    assert body["has_history"] is False and body["model"] == "E07-first" and body["reranked"] is False
    assert len(body["items"]) == 10 and len({i["itemid"] for i in body["items"]}) == 10
    assert {i["source"] for i in body["items"]} <= {"recent", "static"}


def test_history_only_uses_events_of_that_visitor(service, known):
    h = service.history(known)
    assert len(h) > 0 and (h["visitorid"] == known).all() and (h["timestamp"] < service.now_ms).all()


@pytest.mark.parametrize("params", [{"visitorid": 1, "k": 0}, {"visitorid": -1}, {"k": 10}])
def test_bad_input_is_422(client, params):
    assert client.get("/recommend", params=params).status_code == 422


def test_k_above_candidate_n_is_422(client, service):
    assert client.get("/recommend", params={"visitorid": 1, "k": service.n + 1}).status_code == 422


def test_rerank_without_model_is_503(raw_dir):
    with TestClient(create_app(load_service(raw_dir, None))) as c:
        assert c.get("/health").json()["reranker_loaded"] is False
        assert c.get("/recommend", params={"visitorid": 1, "rerank": True}).status_code == 503
        assert c.get("/recommend", params={"visitorid": 1}).status_code == 200


@pytest.fixture(scope="module")
def offline_ctx(raw_dir):
    """Test evaluation context, built through the offline path whose numbers are in the README.

    The offline path is scripts/run_ranker.py.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_ranker import Setup

    return Setup(raw_dir).eval_setup("test")["ctx"]


def test_api_lists_equal_offline_e07_first_and_e08(client, service, offline_ctx):
    """Decision 2026-12-17: co-visitation table from train + val, static popularity from train.

    The same as evaluation.
    """
    assert list(service.ctx.static) == list(offline_ctx.static)
    assert service.ctx.table.keys() == offline_ctx.table.keys()
    visitors = service.events["visitorid"].drop_duplicates().sample(n=15, random_state=0).tolist() + [UNKNOWN]
    for v in visitors:
        req, hist = request(service, v), service.history(v)
        e07 = candidates(req, hist, offline_ctx, 10)["itemid"].tolist()
        body = client.get("/recommend", params={"visitorid": v}).json()
        assert [i["itemid"] for i in body["items"]] == e07
        if len(hist):
            feats = build_features(req, hist, offline_ctx, service.n)
            e08 = rank_frame(feats, service.booster, 10, history_only=True)["itemid"].tolist()
            body = client.get("/recommend", params={"visitorid": v, "rerank": True}).json()
            assert [i["itemid"] for i in body["items"]] == e08
