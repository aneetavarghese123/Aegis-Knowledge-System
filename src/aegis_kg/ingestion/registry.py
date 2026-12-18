"""Document discovery, metadata classification, and trust-tier assignment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from aegis_kg.models import DocStatus, SourceDocument, TRUST_RANK, TrustTier


SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".xlsx", ".docx", ".pptx", ".png", ".json"}


def make_doc_id(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").strip("/")
    return f"DOC:{norm}"


def classify_document_initial(rel_path: str, file_size: int) -> SourceDocument:
    """Assign initial SourceDocument metadata from path conventions; refined after content inspection."""
    norm = rel_path.replace("\\", "/")
    ext = Path(norm).suffix.lower()
    lower = norm.lower()
    doc_id = make_doc_id(norm)

    # Default classification by folder/type
    trust_tier = TrustTier.T2_OFFICIAL_MANUAL
    status = DocStatus.ACTIVE
    doc_code: Optional[str] = None
    doc_revision: Optional[str] = None
    applies_to = "unspecified"
    notes = ""

    if "engineering_bulletins/" in lower or Path(lower).name.startswith("ecn-"):
        trust_tier = TrustTier.T1_AUTHORITATIVE_ECN
        status = DocStatus.ACTIVE
        m = re.search(r"(ecn-\d+)", lower)
        doc_code = m.group(1).upper() if m else None
    elif "reference/" in lower or "configuration/" in lower or "diagrams/" in lower:
        trust_tier = TrustTier.T1_AUTHORITATIVE_REF
        status = DocStatus.ACTIVE
    elif "manuals/" in lower:
        if "legacy" in lower or "_v1" in lower:
            trust_tier = TrustTier.T3_DERIVED_OR_UNCONTROLLED
            status = DocStatus.SUPERSEDED
            applies_to = "< 3.2 (3.0, 3.1)"
            notes = "Legacy CMS export; partially superseded as of software revision 3.2."
        else:
            trust_tier = TrustTier.T2_OFFICIAL_MANUAL
            status = DocStatus.ACTIVE
    elif "low_trust/" in lower:
        trust_tier = TrustTier.T4_LOW_TRUST_FIELD
        status = DocStatus.LOW_TRUST
        notes = "Informal field engineer notes; unreviewed, undated, no revision control."
    elif "noise/" in lower:
        trust_tier = TrustTier.T5_NOISE_OUT_OF_SCOPE
        status = DocStatus.NOISE
        notes = "Reference safety data sheet; out of scope for equipment control/alarms."
    elif "scans/" in lower or "screenshots/" in lower or "extra/" in lower:
        trust_tier = TrustTier.T3_DERIVED_OR_UNCONTROLLED
        status = DocStatus.UNCONTROLLED if "scans/" in lower else DocStatus.ACTIVE

    return SourceDocument(
        doc_id=doc_id,
        rel_path=norm,
        file_format=ext.lstrip("."),
        doc_code=doc_code,
        doc_revision=doc_revision,
        trust_tier=trust_tier,
        trust_rank=TRUST_RANK[trust_tier],
        status=status,
        applies_to_revisions=applies_to,
        file_size_bytes=file_size,
        notes=notes,
    )


def refine_document_from_text(doc: SourceDocument, full_text: str) -> SourceDocument:
    """Refine doc_code, revision, trust tier, and status using signals inside the parsed content."""
    t = full_text or ""
    tl = t.lower()

    # Detect Document code & revision
    m_code = re.search(r"Document\s+(AEG-[A-Z]{2}-\d+)\s*(?:\||,)?\s*Revision\s+(\d+)", t, re.I)
    if m_code:
        doc.doc_code = m_code.group(1).upper()
        doc.doc_revision = f"Rev {m_code.group(2)}"
    elif not doc.doc_code:
        m_dwg = re.search(r"\((AEG-[A-Z]{2,3}-[A-Z0-9]+)\)", t)
        if m_dwg:
            doc.doc_code = m_dwg.group(1).upper()
        m_sds = re.search(r"SDS Number:\s*([A-Z0-9-]+)", t)
        if m_sds:
            doc.doc_code = m_sds.group(1).upper()

    # Applicability signals
    if "applies to software revision 3.2 and later" in tl:
        doc.applies_to_revisions = ">= 3.2"
    elif "applies to software revisions 3.0 and 3.1 only" in tl:
        doc.applies_to_revisions = "< 3.2 (3.0, 3.1)"
        doc.status = DocStatus.SUPERSEDED
        doc.trust_tier = TrustTier.T3_DERIVED_OR_UNCONTROLLED
        doc.trust_rank = TRUST_RANK[doc.trust_tier]
    elif "effective: software revision 3.2" in tl or "effective software revision 3.2" in tl:
        doc.applies_to_revisions = ">= 3.2 (changes from < 3.2)"

    # Out-of-scope / noise signal
    if "does not describe the operation, maintenance, alarms" in tl:
        doc.trust_tier = TrustTier.T5_NOISE_OUT_OF_SCOPE
        doc.trust_rank = TRUST_RANK[doc.trust_tier]
        doc.status = DocStatus.NOISE

    # Low-trust / uncontrolled signals
    if "not reviewed" in tl or "didn't have a calibrated reference" in tl:
        doc.trust_tier = TrustTier.T4_LOW_TRUST_FIELD
        doc.trust_rank = TRUST_RANK[doc.trust_tier]
        doc.status = DocStatus.LOW_TRUST

    if "uncontrolled copy" in tl:
        doc.status = DocStatus.UNCONTROLLED

    # Title heuristic: first non-empty line
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if lines and not doc.title:
        doc.title = lines[0][:140]

    return doc


def discover_dataset_files(dataset_root: str | Path) -> list[Path]:
    root = Path(dataset_root)
    files: list[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(p)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())
