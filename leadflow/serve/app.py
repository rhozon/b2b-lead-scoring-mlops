"""Scoring service.

    uvicorn leadflow.serve.app:app

The model is read at start-up from `LEADS_MODEL_DIR` (an MLflow model folder or its zip, the
release asset). `LEADS_ACCOUNT_BOOK` may point to the last batch's scores (parquet with account_id
and score) so a single lead's account score includes the account's other leads.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from ..scorer import LeadScorer, load_scorer
from .schemas import BatchRequest, BatchResponse, LeadFeatures, ScoreResponse


def account_book(path: str) -> dict[str, float]:
    s = pd.read_parquet(path, columns=["account_id", "score"]).dropna(subset=["account_id"])
    return s.groupby("account_id").score.max().astype(float).to_dict()


def create_app(scorer: LeadScorer | None = None, book: dict[str, float] | None = None) -> FastAPI:
    state: dict[str, Any] = {"scorer": scorer, "book": dict(book or {})}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["scorer"] is None and os.environ.get("LEADS_MODEL_DIR"):
            state["scorer"] = load_scorer(os.environ["LEADS_MODEL_DIR"])
        if not state["book"] and os.environ.get("LEADS_ACCOUNT_BOOK"):
            state["book"] = account_book(os.environ["LEADS_ACCOUNT_BOOK"])
        yield

    app = FastAPI(title="lead scoring", lifespan=lifespan)

    def _scorer() -> LeadScorer:
        if state["scorer"] is None:
            raise HTTPException(status_code=503, detail="no model loaded")
        return state["scorer"]

    def _score(leads: list[LeadFeatures]) -> list[ScoreResponse]:
        sc = _scorer()
        X = pd.DataFrame([lead.model_dump() for lead in leads])
        res = sc.score_frame(X)
        out = []
        for row in res.itertuples(index=False):
            known = state["book"].get(row.account_id) if row.account_id is not None else None
            acc = max(float(row.score), float(known)) if known is not None else float(row.score)
            out.append(ScoreResponse(lead_id=str(row.lead_id), score=float(row.score), account_score=acc,
                                     reasons=list(row.reasons), model_version=sc.version, warnings=list(row.warnings)))
        return out

    @app.get("/health")
    def health():
        if state["scorer"] is None:
            raise HTTPException(status_code=503, detail="no model loaded")
        return {"status": "ok", "model_version": state["scorer"].version}

    @app.get("/version")
    def version():
        return _scorer().info()

    @app.post("/score", response_model=ScoreResponse)
    def score(lead: LeadFeatures):
        return _score([lead])[0]

    @app.post("/score/batch", response_model=BatchResponse)
    def score_batch(req: BatchRequest):
        return BatchResponse(results=_score(req.leads) if req.leads else [])

    return app


app = create_app()
