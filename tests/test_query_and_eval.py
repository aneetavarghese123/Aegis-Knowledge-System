"""Tests for FastAPI query API and 23-question evaluation harness."""

from pathlib import Path
from fastapi.testclient import TestClient

from aegis_kg.api import create_app
from aegis_kg.eval import run_evaluation
from aegis_kg.store import load_knowledge_store

STORE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "knowledge_store.json"


def test_evaluation_passes_all_23_questions():
    store = load_knowledge_store(STORE_PATH)
    report = run_evaluation(store)
    s = report["summary"]
    assert s["total_questions"] == 23
    assert s["questions_passed"] == 23, f"Failed questions: {[r['id'] for r in report['results'] if not r['passed']]}"
    assert s["abstention_precision"] == 1.0
    assert s["abstention_recall"] == 1.0
    assert s["provenance_citation_hit_rate"] == 1.0


def test_fastapi_endpoints():
    store = load_knowledge_store(STORE_PATH)
    app = create_app(store=store)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/documents").json()) == 20
    assert len(client.get("/api/entities").json()) >= 20

    r = client.post("/api/query", json={"question": "What is the maximum continuous operating temperature of PS-04A?"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "undetermined"
    assert len(data["undetermined_or_gaps"]) >= 1
