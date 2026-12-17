"""API FastAPI: `GET /recommend` dan `GET /health` (`docs/DESIGN.md`, API format).

  uvicorn recsys.api.app:app --port 8000

Lokasi data dan model bisa diganti lewat variabel lingkungan `RECSYS_RAW_DIR` (default `data/raw`)
dan `RECSYS_MODEL` (default `data/models/e08_lgbm.txt`). Tanpa file model, API tetap jalan dengan
E07-first saja, dan `rerank=true` dijawab 503.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from recsys.config import ROOT
from recsys.api.service import RecommenderService, load_service


class Item(BaseModel):
    itemid: int
    rank: int
    source: str  # echo, covisit, recent, static (sumber kandidat E07-first)


class RecommendResponse(BaseModel):
    visitorid: int
    model: str
    reranked: bool
    has_history: bool
    pred_ts: int
    items: list[Item]


class HealthResponse(BaseModel):
    status: str
    reranker_loaded: bool
    data_until: str
    items: int
    candidate_n: int


def _load_from_env() -> RecommenderService:
    raw = Path(os.environ.get("RECSYS_RAW_DIR", ROOT / "data" / "raw"))
    model = Path(os.environ.get("RECSYS_MODEL", ROOT / "data" / "models" / "e08_lgbm.txt"))
    return load_service(raw, model)


def create_app(service: RecommenderService | None = None) -> FastAPI:
    """`service` diisi untuk tes; tanpa itu artefak dimuat sekali saat startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service if service is not None else _load_from_env()
        yield

    app = FastAPI(title="RetailRocket two-stage recommender", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        s: RecommenderService = request.app.state.service
        until = pd.Timestamp(s.now_ms - 1, unit="ms", tz="UTC").isoformat()
        return HealthResponse(status="ok", reranker_loaded=s.reranker_loaded, data_until=until,
                              items=len(s.ctx.items), candidate_n=s.n)

    @app.get("/recommend", response_model=RecommendResponse)
    def recommend(
        request: Request,
        visitorid: int = Query(..., ge=0),
        k: int = Query(10, ge=1),
        rerank: bool = Query(False, description="E08 untuk pembeli dengan history; lainnya tetap E07-first"),
    ) -> RecommendResponse:
        s: RecommenderService = request.app.state.service
        if k > s.n:
            raise HTTPException(422, f"k maksimal {s.n} (candidate_n)")
        if rerank and not s.reranker_loaded:
            raise HTTPException(503, "model E08 tidak dimuat")
        r = s.recommend(visitorid, k, rerank)
        return RecommendResponse(visitorid=r.visitorid, model=r.model, reranked=r.reranked,
                                 has_history=r.has_history, pred_ts=r.pred_ts, items=r.items)

    return app


app = create_app()
