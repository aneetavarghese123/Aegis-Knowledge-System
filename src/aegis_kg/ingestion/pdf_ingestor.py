"""PDF ingestion: born-digital text/tables, vector schematic topology, and scanned PDF OCR."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pymupdf
from rapidocr_onnxruntime import RapidOCR

from aegis_kg.models import (
    EvidenceChunk,
    ExtractionMethod,
    ProvenanceRef,
    SourceDocument,
    TopologyEdge,
)

_OCR_SINGLETON: RapidOCR | None = None


def get_ocr_engine() -> RapidOCR:
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = RapidOCR()
    return _OCR_SINGLETON


def _rgb_name(rgb: tuple[float, float, float] | list[float] | None) -> str:
    if not rgb or len(rgb) < 3:
        return "unknown"
    r, g, b = rgb[:3]
    # Purple-ish
    if r > 0.4 and b > 0.45 and g < 0.4:
        return "purple"
    # Tan / brown-ish
    if r > 0.55 and 0.4 <= g <= 0.65 and b < 0.4:
        return "tan"
    # Grey / charcoal
    if abs(r - g) < 0.08 and abs(g - b) < 0.08 and r < 0.6:
        return "grey"
    return f"rgb({r:.2f},{g:.2f},{b:.2f})"


def _point_to_rect_distance(px: float, py: float, rect: list[float]) -> float:
    x0, y0, x1, y1 = rect
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _extract_polyline_endpoints(drawing: dict[str, Any]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Extract segment endpoints from a PyMuPDF drawing item list."""
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    pts: list[tuple[float, float]] = []
    for it in drawing.get("items", []):
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            pts.append((float(p1.x), float(p1.y)))
            pts.append((float(p2.x), float(p2.y)))
        elif op == "c":
            p1, p4 = it[1], it[-1]
            pts.append((float(p1.x), float(p1.y)))
            pts.append((float(p4.x), float(p4.y)))
    if len(pts) >= 2:
        segments.append((pts[0], pts[-1]))
    return segments


def _deskew_and_enhance(image_bgr: np.ndarray) -> np.ndarray:
    """Deskew scanned image using minAreaRect on dark foreground pixels and apply light contrast boost."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Find angle of dark text pixels
    inv = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    angle = 0.0
    if len(coords) > 100:
        rect = cv2.minAreaRect(coords)
        raw_angle = rect[-1]
        if raw_angle < -45:
            angle = -(90 + raw_angle)
        elif raw_angle > 45:
            angle = 90 - raw_angle
        else:
            angle = -raw_angle
    # Only deskew mild skews (e.g. 0.3 to 12 deg) so we don't rotate portrait text by 90 deg
    if 0.3 <= abs(angle) <= 12.0:
        h, w = image_bgr.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        image_bgr = cv2.warpAffine(
            image_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    # Mild CLAHE on L channel
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


def group_ocr_lines(ocr_results: list[Any], y_tol: float = 14.0) -> tuple[str, float]:
    """Group RapidOCR detections into reading-order lines and compute mean confidence."""
    if not ocr_results:
        return "", 0.0
    items = []
    confs = []
    for box, txt, score in ocr_results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = sum(xs) / 4.0
        cy = sum(ys) / 4.0
        items.append((cy, min(xs), txt.strip(), float(score)))
        confs.append(float(score))
    items.sort(key=lambda x: (x[0], x[1]))

    lines: list[list[tuple[float, float, str, float]]] = []
    for it in items:
        if not lines or abs(it[0] - lines[-1][0][0]) > y_tol:
            lines.append([it])
        else:
            lines[-1].append(it)

    text_lines = []
    for ln in lines:
        ln.sort(key=lambda x: x[1])
        text_lines.append("  |  ".join(x[2] for x in ln if x[2]))
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return "\n".join(text_lines), mean_conf


def _extract_vector_diagram(
    page: pymupdf.Page, doc_meta: SourceDocument, page_num: int
) -> tuple[list[EvidenceChunk], list[TopologyEdge]]:
    """Deterministic vector-geometry extractor for PDF schematics (boxes + connector lines + legend)."""
    chunks: list[EvidenceChunk] = []
    edges: list[TopologyEdge] = []

    drawings = page.get_drawings()
    # Extract word/span text items with bbox
    text_dict = page.get_text("dict")
    text_spans: list[tuple[list[float], str]] = []
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            bbox = list(line["bbox"])
            txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
            if txt:
                text_spans.append((bbox, txt))

    # 1. Identify diagram node boxes (filled rectangles / rounded boxes)
    nodes: list[dict[str, Any]] = []
    connectors: list[dict[str, Any]] = []
    for d in drawings:
        rect = [float(d["rect"].x0), float(d["rect"].y0), float(d["rect"].x1), float(d["rect"].y1)]
        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        if d.get("fill") is not None and w > 30 and h > 15:
            # Find text spans inside this box
            inside = []
            for sb, st in text_spans:
                scx = (sb[0] + sb[2]) / 2.0
                scy = (sb[1] + sb[3]) / 2.0
                if rect[0] - 4 <= scx <= rect[2] + 4 and rect[1] - 4 <= scy <= rect[3] + 4:
                    inside.append((sb[1], st))
            inside.sort(key=lambda x: x[0])
            label = " ".join(x[1] for x in inside).strip()
            if label:
                nodes.append({"rect": rect, "label": label})
        elif d.get("fill") is None and d.get("color") is not None:
            connectors.append(d)

    # 2. Extract legend mapping from color name -> semantics
    legend_map: dict[str, str] = {}
    for _, txt in text_spans:
        tl = txt.lower()
        for cname in ("purple", "grey", "gray", "tan"):
            if cname in tl and (":" in txt or "line" in tl):
                key = "grey" if cname == "gray" else cname
                legend_map[key] = txt.lstrip("—- ").strip()

    # 3. Match connector endpoints to node boxes
    edge_idx = 0
    seen_pairs: set[tuple[str, str, str]] = set()
    for conn in connectors:
        color_rgb = list(conn.get("color")) if conn.get("color") else None
        cname = _rgb_name(color_rgb)
        for p_start, p_end in _extract_polyline_endpoints(conn):
            best_a = min(
                nodes,
                key=lambda n: _point_to_rect_distance(p_start[0], p_start[1], n["rect"]),
                default=None,
            )
            best_b = min(
                nodes,
                key=lambda n: _point_to_rect_distance(p_end[0], p_end[1], n["rect"]),
                default=None,
            )
            if not best_a or not best_b or best_a is best_b:
                continue
            d_a = _point_to_rect_distance(p_start[0], p_start[1], best_a["rect"])
            d_b = _point_to_rect_distance(p_end[0], p_end[1], best_b["rect"])
            if d_a <= 14.0 and d_b <= 14.0:
                a_lbl, b_lbl = best_a["label"], best_b["label"]
                pair_key = tuple(sorted([a_lbl, b_lbl])) + (cname,)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                edge_idx += 1
                edge_type = legend_map.get(cname, f"{cname}_connection")
                chunk_id = f"{doc_meta.doc_id}#p{page_num}_edge_{edge_idx}"
                edge_text = f"Schematic connection ({cname} / {edge_type}): {a_lbl} <-> {b_lbl}"
                chunks.append(
                    EvidenceChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_meta.doc_id,
                        rel_path=doc_meta.rel_path,
                        location=f"page {page_num}, vector edge #{edge_idx} ({cname})",
                        modality="vector_diagram",
                        extraction_method=ExtractionMethod.VECTOR_GEOMETRY,
                        text=edge_text,
                        structured_data={
                            "source_label": a_lbl,
                            "target_label": b_lbl,
                            "color_name": cname,
                            "edge_type": edge_type,
                        },
                        trust_tier=doc_meta.trust_tier,
                    )
                )
                edges.append(
                    TopologyEdge(
                        edge_id=f"EDGE:{doc_meta.rel_path}:{edge_idx}",
                        source_node_id=a_lbl,
                        source_label=a_lbl,
                        target_node_id=b_lbl,
                        target_label=b_lbl,
                        edge_type=edge_type,
                        line_color_rgb=color_rgb,
                        line_color_name=cname,
                        directed=False,
                        provenance=ProvenanceRef(
                            doc_id=doc_meta.doc_id,
                            rel_path=doc_meta.rel_path,
                            location=f"page {page_num}, vector edge #{edge_idx}",
                            chunk_id=chunk_id,
                            extraction_method=ExtractionMethod.VECTOR_GEOMETRY,
                            trust_tier=doc_meta.trust_tier,
                            doc_status=doc_meta.status,
                            excerpt=edge_text,
                            confidence=1.0,
                        ),
                    )
                )

    return chunks, edges


def ingest_pdf(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], list[TopologyEdge], str]:
    """Ingest born-digital PDFs, vector diagram PDFs, or scanned PDFs."""
    chunks: list[EvidenceChunk] = []
    edges: list[TopologyEdge] = []
    full_texts: list[str] = []

    pymupdf_doc = pymupdf.open(str(file_path))
    doc_meta.unit_count = len(pymupdf_doc)
    is_diagram = "diagrams/" in doc_meta.rel_path.lower()

    with pdfplumber.open(str(file_path)) as plumber_doc:
        for idx, page in enumerate(pymupdf_doc, start=1):
            raw_text = page.get_text("text") or ""
            drawings = page.get_drawings()

            # Case A: Scanned PDF page (no selectable text)
            if len(raw_text.strip()) < 20 and len(drawings) < 4:
                pix = page.get_pixmap(dpi=250)
                img_arr = np.frombuffer(pix.tobytes("png"), dtype=np.uint8)
                bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                enhanced = _deskew_and_enhance(bgr)
                ocr = get_ocr_engine()
                res, _ = ocr(enhanced)
                ocr_text, mean_conf = group_ocr_lines(res or [], y_tol=14.0)
                full_texts.append(ocr_text)
                chunk_id = f"{doc_meta.doc_id}#p{idx}_ocr"
                chunks.append(
                    EvidenceChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_meta.doc_id,
                        rel_path=doc_meta.rel_path,
                        location=f"page {idx} (scanned OCR)",
                        modality="scan_ocr",
                        extraction_method=ExtractionMethod.OCR_PIPELINE,
                        text=ocr_text,
                        ocr_confidence=round(mean_conf, 4),
                        trust_tier=doc_meta.trust_tier,
                    )
                )
                if mean_conf < 0.90:
                    doc_meta.ingestion_warnings.append(
                        f"Page {idx} mean OCR confidence {mean_conf:.2f} < 0.90"
                    )
                continue

            # Case B: Vector schematic PDF
            if is_diagram and len(drawings) >= 4:
                v_chunks, v_edges = _extract_vector_diagram(page, doc_meta, idx)
                chunks.extend(v_chunks)
                edges.extend(v_edges)

            # Case C: Born-digital text & tables
            full_texts.append(raw_text)

            # Extract tables via pdfplumber
            plumber_page = plumber_doc.pages[idx - 1]
            tables = plumber_page.extract_tables() or []
            for t_idx, tbl in enumerate(tables, start=1):
                clean_rows = [
                    [re.sub(r"\s+", " ", (cell or "").strip()) for cell in row]
                    for row in tbl
                    if any((cell or "").strip() for cell in row)
                ]
                if not clean_rows:
                    continue
                header = clean_rows[0]
                for r_idx, row in enumerate(clean_rows[1:], start=1):
                    row_str = " | ".join(
                        f"{header[c] if c < len(header) else f'col_{c}'}: {val}"
                        for c, val in enumerate(row)
                    )
                    chunks.append(
                        EvidenceChunk(
                            chunk_id=f"{doc_meta.doc_id}#p{idx}_t{t_idx}_r{r_idx}",
                            doc_id=doc_meta.doc_id,
                            rel_path=doc_meta.rel_path,
                            location=f"page {idx}, table {t_idx}, row {r_idx}",
                            modality="table",
                            extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                            text=row_str,
                            structured_data={"headers": header, "row": row},
                            trust_tier=doc_meta.trust_tier,
                        )
                    )

            # Extract section-scoped prose blocks using PyMuPDF blocks
            current_section = "Header / Preamble"
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))
            for b_idx, blk in enumerate(blocks, start=1):
                if len(blk) >= 7 and blk[6] != 0:
                    continue
                b_txt = re.sub(r"[ \t]+", " ", blk[4]).strip()
                if not b_txt:
                    continue
                first_line = b_txt.splitlines()[0].strip()
                if re.match(r"^\d+(?:\.\d+)?\s+[A-Z]", first_line) and len(first_line) < 90:
                    current_section = first_line
                chunks.append(
                    EvidenceChunk(
                        chunk_id=f"{doc_meta.doc_id}#p{idx}_b{b_idx}",
                        doc_id=doc_meta.doc_id,
                        rel_path=doc_meta.rel_path,
                        location=f"page {idx}, section '{current_section}'",
                        modality="text",
                        extraction_method=ExtractionMethod.DETERMINISTIC_PARSER,
                        text=b_txt,
                        bbox=[round(float(v), 2) for v in blk[:4]],
                        trust_tier=doc_meta.trust_tier,
                    )
                )

    pymupdf_doc.close()
    return chunks, edges, "\n".join(full_texts)
