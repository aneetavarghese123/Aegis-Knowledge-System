"""CLI entrypoint for Aegis Knowledge System (ingest, query, eval, serve)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aegis_kg.eval import run_evaluation
from aegis_kg.query import AegisQueryEngine
from aegis_kg.store import build_knowledge_store, load_knowledge_store, save_knowledge_store

console = Console()
ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT_DIR / "data" / "aegis-dataset"
DEFAULT_STORE = ROOT_DIR / "artifacts" / "knowledge_store.json"
DEFAULT_ARTIFACTS = ROOT_DIR / "artifacts"


def _load_or_build(store_path: Path, dataset_path: Path):
    if store_path.exists():
        return load_knowledge_store(store_path)
    store = build_knowledge_store(dataset_path)
    save_knowledge_store(store, store_path)
    return store


def main() -> None:
    parser = argparse.ArgumentParser(prog="aegis-kg", description="Aegis Series-7 HCS Knowledge System")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest dataset and build KnowledgeStore JSON")
    p_ing.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_ing.add_argument("--out", type=Path, default=DEFAULT_STORE)

    p_q = sub.add_parser("query", help="Ask a natural-language question with provenance")
    p_q.add_argument("question", type=str)
    p_q.add_argument("--store", type=Path, default=DEFAULT_STORE)
    p_q.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_q.add_argument("--json", action="store_true", help="Print full JSON response")

    p_eval = sub.add_parser("eval", help="Run 23-question quantitative evaluation harness")
    p_eval.add_argument("--store", type=Path, default=DEFAULT_STORE)
    p_eval.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_eval.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS)

    p_srv = sub.add_parser("serve", help="Start FastAPI Web UI and API server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.cmd == "ingest":
        store = build_knowledge_store(args.dataset)
        save_knowledge_store(store, args.out)
        console.print(Panel.fit(json.dumps(store.stats.model_dump(), indent=2), title=f"Ingested -> {args.out}"))

    elif args.cmd == "query":
        store = _load_or_build(args.store, args.dataset)
        engine = AegisQueryEngine(store)
        resp = engine.query(args.question)
        if args.json:
            print(resp.model_dump_json(indent=2))
            return
        console.print(Panel(resp.answer, title=f"[{resp.status.value}] Confidence: {resp.confidence_label} ({resp.confidence_score})"))
        if resp.evidence:
            tbl = Table(title="Evidence Provenance")
            tbl.add_column("Source")
            tbl.add_column("Location")
            tbl.add_column("Trust")
            for ev in resp.evidence:
                tbl.add_row(ev.rel_path, ev.location, f"{ev.trust_tier.value} ({ev.doc_status.value})")
            console.print(tbl)
        if resp.conflicts_and_versions:
            console.print("[yellow]Conflicts / Version Scopes:[/yellow]", resp.conflicts_and_versions)
        if resp.undetermined_or_gaps:
            console.print("[red]Undetermined / Gaps:[/red]", resp.undetermined_or_gaps)

    elif args.cmd == "eval":
        store = _load_or_build(args.store, args.dataset)
        report = run_evaluation(store, output_dir=args.out_dir)
        console.print(Panel.fit(json.dumps(report["summary"], indent=2), title="23-Question Evaluation Metrics"))

    elif args.cmd == "serve":
        uvicorn.run("aegis_kg.api.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
