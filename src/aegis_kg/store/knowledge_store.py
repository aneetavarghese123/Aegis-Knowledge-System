"""KnowledgeStore builder, persistence, and NetworkX graph view."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx

from aegis_kg.extraction import detect_conflicts, extract_facts_and_gaps
from aegis_kg.ingestion import ingest_dataset
from aegis_kg.models import IngestionStats, KnowledgeStore
from aegis_kg.resolution import build_entities


def build_knowledge_store(dataset_root: str | Path) -> KnowledgeStore:
    root = Path(dataset_root).resolve()
    documents, chunks, raw_edges, _full_texts = ingest_dataset(root)
    entities, alias_index = build_entities(documents, chunks)
    claims, gaps, resolved_edges = extract_facts_and_gaps(
        documents, chunks, entities, alias_index, raw_edges
    )
    conflicts = detect_conflicts(claims)

    fmt_counts = Counter(d.file_format for d in documents.values())
    ocr_confs = [c.ocr_confidence for c in chunks.values() if c.ocr_confidence is not None]

    stats = IngestionStats(
        total_files_discovered=len(documents),
        total_files_ingested=len(documents),
        formats_ingested=dict(fmt_counts),
        total_chunks=len(chunks),
        total_entities=len(entities),
        total_claims=len(claims),
        total_topology_edges=len(resolved_edges),
        total_conflicts=len(conflicts),
        total_explicit_gaps=len(gaps),
        ocr_chunks_count=len(ocr_confs),
        mean_ocr_confidence=round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None,
    )

    return KnowledgeStore(
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset_root=str(root),
        documents=documents,
        chunks=chunks,
        entities=entities,
        claims=claims,
        topology_edges=resolved_edges,
        conflicts=conflicts,
        explicit_gaps=gaps,
        stats=stats,
    )


def save_knowledge_store(store: KnowledgeStore, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(store.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_knowledge_store(path: str | Path) -> KnowledgeStore:
    p = Path(path)
    return KnowledgeStore.model_validate_json(p.read_text(encoding="utf-8"))


def build_networkx_graph(store: KnowledgeStore) -> nx.MultiGraph:
    """Build a NetworkX graph combining topology edges, entity claims, and non-equivalence links."""
    g = nx.MultiGraph()
    for eid, ent in store.entities.items():
        g.add_node(
            eid,
            label=ent.canonical_name,
            entity_type=ent.entity_type,
            status=ent.status,
            firmware_scope=ent.firmware_scope,
        )
    for edge in store.topology_edges:
        g.add_edge(
            edge.source_node_id,
            edge.target_node_id,
            kind="topology",
            edge_type=edge.edge_type,
            color=edge.line_color_name,
            source_doc=edge.provenance.rel_path,
        )
    for ent in store.entities.values():
        for ne in ent.non_equivalences:
            g.add_edge(
                ent.entity_id,
                ne.other_entity_id,
                kind="non_equivalence",
                relationship=ne.relationship,
                reason=ne.reason,
            )
    return g
