"""FastAPI backend exposing query, entity, conflict, graph, document, and evaluation endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from aegis_kg.eval import run_evaluation
from aegis_kg.models import KnowledgeStore, QueryResponse
from aegis_kg.query import AegisQueryEngine
from aegis_kg.store import build_knowledge_store, load_knowledge_store, save_knowledge_store

DEFAULT_STORE_PATH = Path(
    os.environ.get(
        "AEGIS_STORE_PATH",
        Path(__file__).resolve().parents[3] / "artifacts" / "knowledge_store.json",
    )
)
DEFAULT_DATASET_PATH = Path(
    os.environ.get(
        "AEGIS_DATASET_PATH",
        Path(__file__).resolve().parents[3] / "data" / "aegis-dataset",
    )
)
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class QueryRequest(BaseModel):
    question: str


def create_app(store: KnowledgeStore | None = None) -> FastAPI:
    app = FastAPI(
        title="Aegis Series-7 HCS Knowledge System",
        description="Provenance-preserving knowledge ingestion, entity resolution, conflict detection, and query API.",
        version="0.1.0",
    )

    if store is None:
        if DEFAULT_STORE_PATH.exists():
            store = load_knowledge_store(DEFAULT_STORE_PATH)
        else:
            store = build_knowledge_store(DEFAULT_DATASET_PATH)
            save_knowledge_store(store, DEFAULT_STORE_PATH)

    app.state.store = store
    app.state.engine = AegisQueryEngine(store)

    @app.get("/", response_class=HTMLResponse)
    def root() -> str:
        return STATIC_INDEX.read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        st: KnowledgeStore = app.state.store
        return {"status": "ok", "stats": st.stats.model_dump() if st.stats else {}}

    @app.post("/api/query", response_model=QueryResponse)
    def query_endpoint(req: QueryRequest) -> QueryResponse:
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        return app.state.engine.query(req.question)

    @app.get("/api/documents")
    def list_documents() -> list[dict[str, Any]]:
        st: KnowledgeStore = app.state.store
        return [d.model_dump() for d in st.documents.values()]

    @app.get("/api/entities")
    def list_entities() -> list[dict[str, Any]]:
        st: KnowledgeStore = app.state.store
        return [e.model_dump() for e in st.entities.values()]

    @app.get("/api/conflicts")
    def list_conflicts() -> dict[str, Any]:
        st: KnowledgeStore = app.state.store
        return {
            "conflicts": [c.model_dump() for c in st.conflicts],
            "explicit_gaps": [g.model_dump() for g in st.explicit_gaps],
        }

    @app.get("/api/graph")
    def get_graph() -> dict[str, Any]:
        st: KnowledgeStore = app.state.store
        return {
            "entities": [
                {
                    "entity_id": e.entity_id,
                    "canonical_name": e.canonical_name,
                    "entity_type": e.entity_type,
                    "status": e.status,
                }
                for e in st.entities.values()
            ],
            "edges": [e.model_dump() for e in st.topology_edges],
        }

    @app.get("/api/eval")
    def get_eval() -> dict[str, Any]:
        st: KnowledgeStore = app.state.store
        return run_evaluation(st)

    return app


app = create_app()
