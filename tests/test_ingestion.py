"""Tests for multi-format ingestion across all 20 files and 8 formats."""

from pathlib import Path
from aegis_kg.store import load_knowledge_store

STORE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "knowledge_store.json"


def test_all_20_files_and_8_formats_ingested():
    store = load_knowledge_store(STORE_PATH)
    assert store.stats is not None
    assert store.stats.total_files_discovered == 20
    assert store.stats.total_files_ingested == 20
    # 7 file extensions representing 8 logical formats (born-digital PDF + scanned PDF + HTML + XLSX + DOCX + PNG + JSON + PPTX)
    assert set(store.stats.formats_ingested.keys()) == {"pdf", "html", "xlsx", "docx", "png", "json", "pptx"}
    modalities = {c.modality for c in store.chunks.values()}
    assert {"text", "table", "vector_diagram", "raster_diagram", "screenshot", "scan_ocr", "json", "spreadsheet", "presentation"}.issubset(modalities)


def test_scanned_pdf_and_ocr_confidence():
    store = load_knowledge_store(STORE_PATH)
    scan_chunks = [c for c in store.chunks.values() if c.modality == "scan_ocr"]
    assert len(scan_chunks) == 1
    sc = scan_chunks[0]
    assert "2026-01-09" in sc.text
    assert "R.Okafor" in sc.text.replace(" ", "")
    assert sc.ocr_confidence is not None and sc.ocr_confidence >= 0.90


def test_vector_and_cv_diagram_topology_recovered():
    store = load_knowledge_store(STORE_PATH)
    hyd_edges = [e for e in store.topology_edges if "system_diagram_hydraulic.pdf" in e.provenance.rel_path]
    plc_neighbors = {
        e.target_node_id if e.source_node_id == "COMP:PLC-03" else e.source_node_id
        for e in hyd_edges
        if "COMP:PLC-03" in {e.source_node_id, e.target_node_id}
    }
    assert {"COMP:PS-04A", "COMP:HPU", "COMP:IV-21"}.issubset(plc_neighbors)
    elec_edges = [e for e in store.topology_edges if "system_diagram_electrical.png" in e.provenance.rel_path]
    assert len(elec_edges) >= 5
