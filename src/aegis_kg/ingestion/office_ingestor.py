"""Deterministic ingestors for DOCX, XLSX, PPTX, HTML, and JSON files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import openpyxl
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pptx import Presentation

from aegis_kg.models import EvidenceChunk, ExtractionMethod, SourceDocument


def ingest_docx(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], str]:
    doc = DocxDocument(str(file_path))
    chunks: list[EvidenceChunk] = []
    texts: list[str] = []

    p_idx = 0
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        p_idx += 1
        texts.append(txt)
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc_meta.doc_id}#para_{p_idx}",
                doc_id=doc_meta.doc_id,
                rel_path=doc_meta.rel_path,
                location=f"paragraph {p_idx}",
                modality="text",
                extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                text=txt,
                trust_tier=doc_meta.trust_tier,
            )
        )

    for t_idx, tbl in enumerate(doc.tables, start=1):
        rows = [[re.sub(r"\s+", " ", cell.text.strip()) for cell in row.cells] for row in tbl.rows]
        if not rows:
            continue
        header = rows[0]
        for r_idx, row in enumerate(rows[1:], start=1):
            row_str = " | ".join(
                f"{header[c] if c < len(header) else f'col_{c}'}: {val}"
                for c, val in enumerate(row)
            )
            texts.append(row_str)
            chunks.append(
                EvidenceChunk(
                    chunk_id=f"{doc_meta.doc_id}#tbl{t_idx}_r{r_idx}",
                    doc_id=doc_meta.doc_id,
                    rel_path=doc_meta.rel_path,
                    location=f"table {t_idx}, row {r_idx}",
                    modality="table",
                    extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                    text=row_str,
                    structured_data={"headers": header, "row": row},
                    trust_tier=doc_meta.trust_tier,
                )
            )

    doc_meta.unit_count = p_idx + len(doc.tables)
    return chunks, "\n".join(texts)


def ingest_xlsx(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], str]:
    wb = openpyxl.load_workbook(str(file_path), data_only=True)
    chunks: list[EvidenceChunk] = []
    texts: list[str] = []
    doc_meta.unit_count = len(wb.sheetnames)

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        all_rows = list(ws.iter_rows(values_only=True))
        if not all_rows:
            continue
        headers = [str(h).strip() if h is not None else f"col_{i+1}" for i, h in enumerate(all_rows[0])]
        for r_idx, row in enumerate(all_rows[1:], start=2):
            if all(v is None or str(v).strip() == "" for v in row):
                continue
            row_dict = {
                headers[c]: (str(val).strip() if val is not None else "")
                for c, val in enumerate(row)
                if c < len(headers)
            }
            row_str = " | ".join(f"{k}: {v}" for k, v in row_dict.items() if v != "")
            texts.append(row_str)
            end_col = openpyxl.utils.get_column_letter(len(headers))
            chunks.append(
                EvidenceChunk(
                    chunk_id=f"{doc_meta.doc_id}#{sheet_name}_r{r_idx}",
                    doc_id=doc_meta.doc_id,
                    rel_path=doc_meta.rel_path,
                    location=f"sheet '{sheet_name}', row {r_idx} (A{r_idx}:{end_col}{r_idx})",
                    modality="spreadsheet",
                    extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                    text=row_str,
                    structured_data={"sheet": sheet_name, "row_num": r_idx, "data": row_dict},
                    trust_tier=doc_meta.trust_tier,
                )
            )
    wb.close()
    return chunks, "\n".join(texts)


def ingest_pptx(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], str]:
    prs = Presentation(str(file_path))
    chunks: list[EvidenceChunk] = []
    texts: list[str] = []
    doc_meta.unit_count = len(prs.slides)

    for s_idx, slide in enumerate(prs.slides, start=1):
        slide_lines: list[str] = []
        table_rows: list[dict[str, Any]] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    t = p.text.strip()
                    if t:
                        slide_lines.append(t)
            if shape.has_table:
                tbl = shape.table
                rows = [[re.sub(r"\s+", " ", c.text.strip()) for c in r.cells] for r in tbl.rows]
                if rows:
                    hdr = rows[0]
                    for r in rows[1:]:
                        r_str = " | ".join(
                            f"{hdr[i] if i < len(hdr) else f'col_{i}'}: {v}"
                            for i, v in enumerate(r)
                        )
                        slide_lines.append(r_str)
                        table_rows.append({"headers": hdr, "row": r})

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_lines.append(f"[Speaker Notes]: {notes}")

        slide_text = "\n".join(slide_lines)
        texts.append(slide_text)
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc_meta.doc_id}#slide_{s_idx}",
                doc_id=doc_meta.doc_id,
                rel_path=doc_meta.rel_path,
                location=f"slide {s_idx}",
                modality="presentation",
                extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                text=slide_text,
                structured_data={"tables": table_rows} if table_rows else None,
                trust_tier=doc_meta.trust_tier,
            )
        )
    return chunks, "\n".join(texts)


def ingest_html(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], str]:
    raw_html = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "lxml")
    chunks: list[EvidenceChunk] = []
    texts: list[str] = []
    doc_meta.unit_count = 1

    body = soup.body or soup
    current_section = "Document Header"
    elem_idx = 0

    for el in body.find_all(["h1", "h2", "h3", "p", "div", "ul", "ol", "table"], recursive=False):
        tag = el.name.lower()
        if tag in {"h1", "h2", "h3"}:
            current_section = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            texts.append(current_section)
            continue
        if tag == "table":
            rows = []
            for tr in el.find_all("tr"):
                cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append(cells)
            if rows:
                hdr = rows[0]
                for r_i, row in enumerate(rows[1:], start=1):
                    r_str = " | ".join(
                        f"{hdr[c] if c < len(hdr) else f'col_{c}'}: {v}"
                        for c, v in enumerate(row)
                    )
                    elem_idx += 1
                    texts.append(r_str)
                    chunks.append(
                        EvidenceChunk(
                            chunk_id=f"{doc_meta.doc_id}#html_{elem_idx}",
                            doc_id=doc_meta.doc_id,
                            rel_path=doc_meta.rel_path,
                            location=f"section '{current_section}', table row {r_i}",
                            modality="table",
                            extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                            text=r_str,
                            structured_data={"headers": hdr, "row": row},
                            trust_tier=doc_meta.trust_tier,
                        )
                    )
            continue
        if tag in {"ul", "ol"}:
            items = [re.sub(r"\s+", " ", li.get_text(" ", strip=True)) for li in el.find_all("li")]
            txt = "\n".join(f"- {it}" for it in items if it)
        else:
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if not txt:
            continue
        elem_idx += 1
        texts.append(txt)
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc_meta.doc_id}#html_{elem_idx}",
                doc_id=doc_meta.doc_id,
                rel_path=doc_meta.rel_path,
                location=f"section '{current_section}'",
                modality="text",
                extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                text=txt,
                trust_tier=doc_meta.trust_tier,
            )
        )

    return chunks, "\n".join(texts)


def _flatten_json(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                items.extend(_flatten_json(v, path))
            else:
                items.append((path, v))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            path = f"{prefix}[{i}]"
            if isinstance(v, (dict, list)):
                items.extend(_flatten_json(v, path))
            else:
                items.append((path, v))
    else:
        items.append((prefix, obj))
    return items


def ingest_json(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], str]:
    raw = file_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    chunks: list[EvidenceChunk] = []
    texts: list[str] = []

    flat = _flatten_json(data)
    doc_meta.unit_count = len(flat)
    for idx, (jpath, val) in enumerate(flat, start=1):
        line = f"{jpath} = {json.dumps(val)}"
        texts.append(line)
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc_meta.doc_id}#json_{idx}",
                doc_id=doc_meta.doc_id,
                rel_path=doc_meta.rel_path,
                location=f"JSON path '{jpath}'",
                modality="json",
                extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                text=line,
                structured_data={"path": jpath, "value": val},
                trust_tier=doc_meta.trust_tier,
            )
        )

    # Also store top-level structured JSON snapshot chunk for structured extractors
    chunks.append(
        EvidenceChunk(
            chunk_id=f"{doc_meta.doc_id}#json_root",
            doc_id=doc_meta.doc_id,
            rel_path=doc_meta.rel_path,
            location="JSON root",
            modality="json",
            extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
            text=raw,
            structured_data=data,
            trust_tier=doc_meta.trust_tier,
        )
    )
    return chunks, "\n".join(texts)
