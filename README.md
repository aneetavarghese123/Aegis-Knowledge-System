# Aegis Series-7 HCS — Provenance-Preserving Knowledge Ingestion & Query System

A structured, provenance-preserving knowledge ingestion, entity-resolution, conflict-aware reasoning, and evaluation system for the **Aegis Series-7 Hydraulic Control System (`aegis-dataset/`)**.

## 1. Architecture Overview

```
Raw 20-File Corpus (8 Formats, 5 Trust Tiers)
  │
  ├── Deterministic Parsers ──► JSON, XLSX, DOCX, PPTX, HTML, Born-Digital PDF (text + pdfplumber tables)
  ├── Vector Geometry Extractor ──► PyMuPDF boxes + RGB connector matching (AEG-DWG-H01, AEG-DWG-W03)
  └── Local Neural OCR + CV ──► OpenCV deskew/CLAHE/box-mask + RapidOCR (scanned PDF, PNG diagrams, HMI)
  │
  ▼
EvidenceChunks (273 chunks with doc_id, location, extraction_method, trust_tier, OCR confidence)
  │
  ▼
Entity Resolver & Non-Equivalence Guards (23 CanonicalEntities)
  ├── Punctuation & OCR normalization (P.S.04-A / PS-o4A -> COMP:PS-04A)
  ├── Cross-reference wiring rules (PRESSURE XDCR @ TB-7/J-14 -> COMP:PS-04A)
  └── Negative guards (PS-04 != PS-04A [superseded_by]; PS-04 != PS-40 [distinct_component])
  │
  ▼
Fact & Conflict Extraction (132 FactClaims, 21 TopologyEdges, 3 ConflictRecords, 3 CorpusGaps)
  │
  ▼
Hybrid Query Engine + FastAPI Web UI + CLI + 23-Question Evaluation Harness
```

## 2. Intermediate Knowledge Representation (IKR)

Defined in [`src/aegis_kg/models.py`](src/aegis_kg/models.py) using Pydantic v2 schemas:

- **`SourceDocument`**: Tracks `doc_id`, `rel_path`, `file_format`, `doc_code`, `doc_revision`, `trust_tier` (`T1_authoritative_ecn`, `T1_authoritative_ref`, `T2_official_manual`, `T3_derived_or_uncontrolled`, `T4_low_trust_field`, `T5_noise_out_of_scope`), `status` (`active`, `superseded`, `uncontrolled`, `low_trust`, `noise`), and `applies_to_revisions`.
- **`EvidenceChunk`**: Immutable extracted unit preserving `chunk_id`, `location` (page/section, sheet/row/cells, slide, JSON dot-path, bbox), `modality`, `extraction_method`, and `ocr_confidence`.
- **`CanonicalEntity`**: Resolved component, alarm, software revision, or config key with provenance-backed `AliasRecord`s and explicit `NonEquivalenceRecord`s.
- **`FactClaim`**: Atomic `(subject_id, predicate, object_value)` assertion with `qualifiers` (`firmware_scope`, `superseded`, `low_trust`, `line_color`, `persistence_seconds`), `trust_tier`, and `ProvenanceRef[]`.
- **`TopologyEdge`**: Physical/signal/wiring link extracted geometrically from vector PDFs or via OpenCV contour/line detection on raster diagrams.
- **`ConflictRecord` & `CorpusGapRecord`**: First-class representations of version evolutions, low-trust contradictions, schematic ambiguities, and explicit corpus omissions.

## 3. Deterministic/Rule-Based vs. Model-Based Choices

| Pipeline Step | Mechanism | Classification | Rationale |
|---|---|---|---|
| JSON, XLSX, DOCX, PPTX, HTML, Born-digital PDF | `json`, `openpyxl`, `python-docx`, `python-pptx`, `BeautifulSoup`, `pymupdf` + `pdfplumber` | **Deterministic** | Preserves exact structural hierarchy, cell coordinates, JSON paths, and tables with zero loss or hallucination. |
| Vector schematic topology (`AEG-DWG-H01`, `AEG-DWG-W03`) | `pymupdf.Page.get_drawings()` + endpoint-to-bbox proximity + RGB legend matching | **Deterministic Geometry** | Connectivity in `system_diagram_hydraulic.pdf` is encoded in vector lines/colors, not prose. |
| Scanned PDF & PNG text extraction | OpenCV deskew (`minAreaRect`) + CLAHE + `RapidOCR` (ONNX DBNet + CRNN) | **Model-Based (Local Neural OCR)** | `scanned_appendix_calibration.pdf` has 0 embedded text chars; PNG screenshots/diagrams bake values into pixels. |
| Raster diagram topology (`AEG-DWG-E02`) | OpenCV blue-fill box contour mask + masked `HoughLinesP` tracing | **Deterministic CV** | Recovers electrical schematic connections without an external VLM. |
| Entity normalization & negative guards | Regex tag normalization + register/wiring rules + digit-identity guards | **Deterministic / Rule-Based** | Fuzzy edit-distance matching would dangerously merge `PS-04`, `PS-04A`, and `PS-40` (edit distance = 1). |
| Fact & conflict extraction | Schema-guided JSON/table mappers + regex/section semantic rules | **Deterministic + Rule-Based** | Every claim traces cleanly to an exact excerpt/location; avoids LLM hallucination on safety-critical specs. |
| Query synthesis & retrieval | Entity/predicate lookup + BM25 fallback + explicit gap/conflict rules | **Deterministic Hybrid** | Guarantees honest abstention (`undetermined`) on out-of-corpus questions and surfaces conflicts consistently. |

## 4. What We Chose NOT to Do (and Why)

1. **No unguarded fuzzy string / embedding entity merging**: `PS-04`, `PS-04A`, and `PS-40` differ by a single character (`A` or digit swap `04`/`40`). Embedding similarity or Levenshtein matching merges distinct hardware across safety boundaries. We instead use strict punctuation/OCR normalization plus explicit `NonEquivalenceRecord` guards.
2. **No silent conflict resolution (no "latest-only" overwrite)**: Keeping superseded (`180 bar`, `PS-04`), active (`200 bar`, `PS-04A`), and low-trust (`~175 bar` field notes) claims in the same `KnowledgeStore` with `qualifiers` and `ConflictRecord`s allows version-conditional answers (`Q2`, `Q9`, `Q16`, `Q18`).
3. **No ungrounded free-form LLM guessing**: When the corpus lacks a fact (e.g., `PS-04A` max operating temperature, `IV-21` MTBF, `ECN-1058` approver, `400V 3-phase` compatibility, electrical `voltage sensor` calibration interval), the system abstains with `status = "undetermined"` and cites what *is* or *isn't* present.
4. **No vector-only chunk RAG**: Pure chunk RAG fails on `system_diagram_hydraulic.pdf` (connectivity is in lines/colors, not text) and cannot distinguish `PS-04` vs `PS-04A` vs `PS-40` reliably.

## 5. Loss & Confidence Analysis

- **OCR Normalization & Skew Sensitivity**: RapidOCR achieved a mean confidence of **0.9828** across 5 OCR chunks, but occasional spacing drops (e.g., `AEGISSERIES-7HCS-HOME`) and `0`/`o` confusion (`PS-o4A` in `scanned_appendix_calibration.pdf`) occur on scanned/small fonts. We mitigate this via CLAHE contrast enhancement, `minAreaRect` deskewing, and targeted `PS-o4A` -> `PS04A` normalization.
- **Schematic Legend vs. Stroke Ambiguity (`CONF-003`)**: In `system_diagram_hydraulic.pdf`, the direct line between `PLC-03` and `HPU` is stroked in grey (legend: `"hydraulic fluid path"`), whereas `PS-04A` and `IV-21` lines to `PLC-03` are purple (`"control/signal connections"`). Our extractor preserves the edge verbatim and logs `CONF-003` rather than silently relabeling it.
- **Rule-Extractor Scope Boundary**: Rule-based prose extraction achieves 100% precision on the Aegis documentation package but requires new rule patterns (or a strictly provenance-constrained LLM extraction step) to generalize to arbitrary unseen industrial domains.

## 6. Quickstart

```powershell
# 1. Setup virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"

# 2. Ingest all 20 files into artifacts/knowledge_store.json
.\.venv\Scripts\python.exe -m aegis_kg ingest

# 3. Run 23-question quantitative evaluation harness
.\.venv\Scripts\python.exe -m aegis_kg eval

# 4. Run automated test suite
.\.venv\Scripts\python.exe -m pytest tests -v

# 5. Query from CLI
.\.venv\Scripts\python.exe -m aegis_kg query "Is PS-04 the same component as PS-04A?"

# 6. Launch interactive Web UI & FastAPI server (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m aegis_kg serve --port 8000
```

## 7. Quantitative Evaluation Results (`evaluation-questions.pdf`)

Evaluated across all **23/23** benchmark questions (`artifacts/eval_results.json`, `artifacts/eval_report.md`):

- **Questions Passed**: **23 / 23 (100.0%)**
- **Answerable Key-Fact Recall (Q1–Q18)**: **100.0%**
- **Provenance Citation Hit Rate**: **100.0%**
- **Conflict & Version-Scope Surface Rate**: **100.0%**
- **Entity Resolution Accuracy (Q4, Q11, Q13, Q17)**: **100.0%**
- **Abstention / Gap Precision & Recall (Q19–Q23)**: **100.0% / 100.0% (F1 = 1.00)**
- **Mean / P95 Query Latency**: **0.12 ms / 0.26 ms**
