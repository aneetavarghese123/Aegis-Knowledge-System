"""Unified multi-format ingestion orchestrator."""

from __future__ import annotations

from pathlib import Path

from aegis_kg.ingestion.image_ingestor import ingest_png
from aegis_kg.ingestion.office_ingestor import (
    ingest_docx,
    ingest_html,
    ingest_json,
    ingest_pptx,
    ingest_xlsx,
)
from aegis_kg.ingestion.pdf_ingestor import ingest_pdf
from aegis_kg.ingestion.registry import (
    classify_document_initial,
    discover_dataset_files,
    refine_document_from_text,
)
from aegis_kg.models import EvidenceChunk, SourceDocument, TopologyEdge


def ingest_dataset(
    dataset_root: str | Path,
) -> tuple[dict[str, SourceDocument], dict[str, EvidenceChunk], list[TopologyEdge], dict[str, str]]:
    """Ingest all supported files in dataset_root and return documents, chunks, topology edges, and full texts."""
    root = Path(dataset_root)
    files = discover_dataset_files(root)

    documents: dict[str, SourceDocument] = {}
    chunks: dict[str, EvidenceChunk] = {}
    edges: list[TopologyEdge] = []
    full_texts: dict[str, str] = {}

    for fp in files:
        rel_path = fp.relative_to(root).as_posix()
        doc_meta = classify_document_initial(rel_path, fp.stat().st_size)
        ext = fp.suffix.lower()

        file_chunks: list[EvidenceChunk] = []
        file_edges: list[TopologyEdge] = []
        raw_full_text = ""

        if ext == ".pdf":
            file_chunks, file_edges, raw_full_text = ingest_pdf(fp, doc_meta)
        elif ext == ".docx":
            file_chunks, raw_full_text = ingest_docx(fp, doc_meta)
        elif ext == ".xlsx":
            file_chunks, raw_full_text = ingest_xlsx(fp, doc_meta)
        elif ext == ".pptx":
            file_chunks, raw_full_text = ingest_pptx(fp, doc_meta)
        elif ext in {".html", ".htm"}:
            file_chunks, raw_full_text = ingest_html(fp, doc_meta)
        elif ext == ".json":
            file_chunks, raw_full_text = ingest_json(fp, doc_meta)
        elif ext == ".png":
            file_chunks, file_edges, raw_full_text = ingest_png(fp, doc_meta)

        doc_meta = refine_document_from_text(doc_meta, raw_full_text)
        # Propagate refined trust_tier into chunks
        for ch in file_chunks:
            ch.trust_tier = doc_meta.trust_tier
            chunks[ch.chunk_id] = ch

        documents[doc_meta.doc_id] = doc_meta
        edges.extend(file_edges)
        full_texts[doc_meta.doc_id] = raw_full_text

    return documents, chunks, edges, full_texts
