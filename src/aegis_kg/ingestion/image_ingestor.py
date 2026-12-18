"""Raster PNG ingestion: multi-pass OCR + OpenCV box/line topology extraction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from aegis_kg.ingestion.pdf_ingestor import get_ocr_engine, group_ocr_lines
from aegis_kg.models import (
    EvidenceChunk,
    ExtractionMethod,
    ProvenanceRef,
    SourceDocument,
    TopologyEdge,
)


def _extract_raster_diagram_topology(
    bgr: np.ndarray,
    ocr_boxes: list[tuple[list[float], str]],
    doc_meta: SourceDocument,
) -> tuple[list[EvidenceChunk], list[TopologyEdge]]:
    """Detect diagram node boxes via fill/contours and trace straight line connections between boxes."""
    h_img, w_img = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Find rectangular boxes by blue-tinted fill mask first (typical schematic node fill), with Canny fallback
    b_ch, _g_ch, r_ch = cv2.split(bgr)
    fill_mask = ((b_ch.astype(np.int16) - r_ch.astype(np.int16)) > 6).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fill_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidate_boxes: list[list[float]] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 60 <= w <= 0.6 * w_img and 25 <= h <= 0.4 * h_img:
            candidate_boxes.append([float(x), float(y), float(x + w), float(y + h)])

    if len(candidate_boxes) < 2:
        edges_img = cv2.Canny(gray, 40, 140)
        contours, _ = cv2.findContours(edges_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if 80 <= w <= 0.6 * w_img and 35 <= h <= 0.4 * h_img:
                aspect = w / float(h)
                if 1.4 <= aspect <= 8.0:
                    candidate_boxes.append([float(x), float(y), float(x + w), float(y + h)])

    # Deduplicate overlapping boxes (keep largest)
    candidate_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    boxes: list[list[float]] = []
    for b in candidate_boxes:
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        if any(eb[0] <= cx <= eb[2] and eb[1] <= cy <= eb[3] for eb in boxes):
            continue
        boxes.append(b)

    # Assign OCR text inside each box
    nodes: list[dict[str, Any]] = []
    for b in boxes:
        inside = []
        for ob, txt in ocr_boxes:
            ocx = (ob[0] + ob[2]) / 2.0
            ocy = (ob[1] + ob[3]) / 2.0
            if b[0] - 8 <= ocx <= b[2] + 8 and b[1] - 8 <= ocy <= b[3] + 8:
                inside.append((ob[1], txt))
        inside.sort(key=lambda x: x[0])
        lbl = " ".join(x[1] for x in inside).strip()
        if lbl:
            nodes.append({"rect": b, "label": lbl})

    if len(nodes) < 2:
        return [], []

    # Mask out node interiors to isolate connecting lines
    line_mask = (gray < 200).astype(np.uint8) * 255
    for n in nodes:
        x0, y0, x1, y1 = [int(v) for v in n["rect"]]
        cv2.rectangle(line_mask, (max(0, x0 - 2), max(0, y0 - 2)), (min(w_img, x1 + 2), min(h_img, y1 + 2)), 0, -1)

    # Detect line segments via HoughLinesP
    lines = cv2.HoughLinesP(line_mask, 1, np.pi / 180, threshold=25, minLineLength=25, maxLineGap=10)
    chunks: list[EvidenceChunk] = []
    topo_edges: list[TopologyEdge] = []
    seen: set[tuple[str, str]] = set()

    def _dist_pt_rect(px: float, py: float, r: list[float]) -> float:
        dx = max(r[0] - px, 0.0, px - r[2])
        dy = max(r[1] - py, 0.0, py - r[3])
        return math.hypot(dx, dy)

    edge_idx = 0
    if lines is not None:
        for ln in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in ln]
            na = min(nodes, key=lambda n: _dist_pt_rect(x1, y1, n["rect"]))
            nb = min(nodes, key=lambda n: _dist_pt_rect(x2, y2, n["rect"]))
            if na is nb:
                continue
            if _dist_pt_rect(x1, y1, na["rect"]) <= 18.0 and _dist_pt_rect(x2, y2, nb["rect"]) <= 18.0:
                pair = tuple(sorted([na["label"], nb["label"]]))
                if pair in seen:
                    continue
                seen.add(pair)
                edge_idx += 1
                chunk_id = f"{doc_meta.doc_id}#cv_edge_{edge_idx}"
                txt = f"Electrical schematic connection: {na['label']} <-> {nb['label']}"
                chunks.append(
                    EvidenceChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_meta.doc_id,
                        rel_path=doc_meta.rel_path,
                        location=f"raster diagram CV edge #{edge_idx}",
                        modality="raster_diagram",
                        extraction_method=ExtractionMethod.CV_TOPOLOGY,
                        text=txt,
                        structured_data={"source_label": na["label"], "target_label": nb["label"]},
                        trust_tier=doc_meta.trust_tier,
                    )
                )
                topo_edges.append(
                    TopologyEdge(
                        edge_id=f"EDGE:{doc_meta.rel_path}:{edge_idx}",
                        source_node_id=na["label"],
                        source_label=na["label"],
                        target_node_id=nb["label"],
                        target_label=nb["label"],
                        edge_type="electrical_power_or_interlock_wiring",
                        directed=False,
                        provenance=ProvenanceRef(
                            doc_id=doc_meta.doc_id,
                            rel_path=doc_meta.rel_path,
                            location=f"raster diagram CV edge #{edge_idx}",
                            chunk_id=chunk_id,
                            extraction_method=ExtractionMethod.CV_TOPOLOGY,
                            trust_tier=doc_meta.trust_tier,
                            doc_status=doc_meta.status,
                            excerpt=txt,
                            confidence=0.9,
                        ),
                    )
                )

    return chunks, topo_edges


def ingest_png(file_path: Path, doc_meta: SourceDocument) -> tuple[list[EvidenceChunk], list[TopologyEdge], str]:
    bgr = cv2.imread(str(file_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {file_path}")
    doc_meta.unit_count = 1
    ocr = get_ocr_engine()

    # Pass 1: original image
    res_orig, _ = ocr(bgr)
    # Pass 2: CLAHE contrast-enhanced grayscale (helps low-contrast annotations)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    res_clahe, _ = ocr(clahe)

    # Choose the pass with higher total confident characters, or merge unique detections
    best_res = res_clahe if len(res_clahe or []) >= len(res_orig or []) else res_orig
    grouped_text, mean_conf = group_ocr_lines(best_res or [], y_tol=14.0)

    is_diagram = "diagrams/" in doc_meta.rel_path.lower()
    modality = "raster_diagram" if is_diagram else "screenshot"

    chunks: list[EvidenceChunk] = [
        EvidenceChunk(
            chunk_id=f"{doc_meta.doc_id}#ocr_main",
            doc_id=doc_meta.doc_id,
            rel_path=doc_meta.rel_path,
            location="full image (OCR reading-order rows)",
            modality=modality,
            extraction_method=ExtractionMethod.OCR_PIPELINE,
            text=grouped_text,
            ocr_confidence=round(mean_conf, 4),
            trust_tier=doc_meta.trust_tier,
        )
    ]
    if mean_conf < 0.90:
        doc_meta.ingestion_warnings.append(f"Image mean OCR confidence {mean_conf:.2f} < 0.90")

    edges: list[TopologyEdge] = []
    if is_diagram and best_res:
        ocr_boxes = []
        for box, txt, _ in best_res:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            ocr_boxes.append(([min(xs), min(ys), max(xs), max(ys)], txt.strip()))
        cv_chunks, cv_edges = _extract_raster_diagram_topology(bgr, ocr_boxes, doc_meta)
        chunks.extend(cv_chunks)
        edges.extend(cv_edges)

    return chunks, edges, grouped_text
