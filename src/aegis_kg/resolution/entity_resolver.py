"""Deterministic + rule-based entity resolution, alias normalization, and non-equivalence guards."""

from __future__ import annotations

import re
from typing import Optional

from aegis_kg.models import (
    AliasRecord,
    CanonicalEntity,
    DocStatus,
    EvidenceChunk,
    ExtractionMethod,
    NonEquivalenceRecord,
    ProvenanceRef,
    SourceDocument,
    TrustTier,
)


def normalize_tag(raw: str) -> str:
    """Normalize punctuation/separators while fixing common OCR O/0 confusion in ID prefixes."""
    s = raw.strip().upper()
    # Fix OCR 'O' in numeric part like PS-O4A -> PS-04A
    s = re.sub(r"\b(PS|IV|PLC|TB|KA|A)([-.\s]*)O(\d)", r"\g<1>\g<2>0\g<3>", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def _make_prov(
    chunk: EvidenceChunk, doc: SourceDocument, excerpt: str, method: ExtractionMethod = ExtractionMethod.RULE_EXTRACTOR
) -> ProvenanceRef:
    return ProvenanceRef(
        doc_id=doc.doc_id,
        rel_path=doc.rel_path,
        location=chunk.location,
        chunk_id=chunk.chunk_id,
        extraction_method=method,
        trust_tier=doc.trust_tier,
        doc_status=doc.status,
        excerpt=excerpt[:260],
        confidence=chunk.ocr_confidence if chunk.ocr_confidence is not None else 1.0,
    )


def build_entities(
    documents: dict[str, SourceDocument],
    chunks: dict[str, EvidenceChunk],
) -> tuple[dict[str, CanonicalEntity], dict[str, str]]:
    """
    Build CanonicalEntity registry from component_register.xlsx + cross-document aliases,
    and return (entities, normalized_alias_to_entity_id).
    """
    entities: dict[str, CanonicalEntity] = {}
    alias_index: dict[str, str] = {}

    def register_alias(entity_id: str, surface: str, doc: SourceDocument, chunk: EvidenceChunk, rule: str) -> None:
        if not surface or surface in {"—", "-", "N/A"}:
            return
        norm = normalize_tag(surface)
        if not norm:
            return
        ent = entities[entity_id]
        if not any(a.surface_form == surface and a.source_doc_id == doc.doc_id for a in ent.aliases):
            ent.aliases.append(
                AliasRecord(
                    surface_form=surface,
                    normalized_form=norm,
                    source_doc_id=doc.doc_id,
                    location=chunk.location,
                    match_rule=rule,
                )
            )
        # Never overwrite an existing distinct entity mapping on ambiguous short tokens
        if norm not in alias_index:
            alias_index[norm] = entity_id

    # 1. Seed from component_register.xlsx (authoritative register)
    for ch in chunks.values():
        if "component_register.xlsx" not in ch.rel_path or not ch.structured_data:
            continue
        doc = documents[ch.doc_id]
        row = ch.structured_data.get("data", {})
        comp_id = row.get("Component ID (as printed)", "").strip()
        common_name = row.get("Common Name", "").strip()
        aliases_raw = row.get("Known Aliases", "").strip()
        location = row.get("Location", "").strip()
        status = row.get("Status", "Active").strip().lower()
        notes = row.get("Notes", "").strip()
        if not comp_id:
            continue

        etype = "alarm" if re.match(r"^A\d+$", comp_id) else "component"
        eid = f"{'ALARM' if etype == 'alarm' else 'COMP'}:{comp_id}"
        prov = _make_prov(ch, doc, ch.text, ExtractionMethod.DETERMINISTIC_PARSER)

        fw_scope = "all"
        if comp_id == "PS-04":
            fw_scope = "< 3.2"
        elif comp_id == "PS-04A":
            fw_scope = ">= 3.2"

        entities[eid] = CanonicalEntity(
            entity_id=eid,
            entity_type=etype,
            canonical_name=f"{comp_id} ({common_name})" if common_name else comp_id,
            locations=[location] if location and not location.startswith("N/A") else [],
            status=status,
            firmware_scope=fw_scope,
            description=notes,
            provenance=[prov],
        )
        register_alias(eid, comp_id, doc, ch, "component_register_id")
        if common_name:
            register_alias(eid, common_name, doc, ch, "component_register_common_name")
        for al in re.split(r"[;|]", aliases_raw):
            al = al.strip()
            if al:
                register_alias(eid, al, doc, ch, "component_register_alias")

    # 2. Seed Software Revisions from revision_history.xlsx
    for ch in chunks.values():
        if "revision_history.xlsx" not in ch.rel_path or not ch.structured_data:
            continue
        doc = documents[ch.doc_id]
        row = ch.structured_data.get("data", {})
        rev = row.get("Software Revision", "").strip()
        rel_date = row.get("Release Date", "").strip()
        summary = row.get("Summary of Changes", "").strip()
        if not rev:
            continue
        eid = f"SW:{rev}"
        status = "planned" if "planned" in rel_date.lower() else "released"
        entities[eid] = CanonicalEntity(
            entity_id=eid,
            entity_type="software_revision",
            canonical_name=f"Software Revision {rev}",
            status=status,
            firmware_scope=rev,
            description=summary,
            provenance=[_make_prov(ch, doc, ch.text, ExtractionMethod.DETERMINISTIC_PARSER)],
        )
        register_alias(eid, f"rev {rev}", doc, ch, "revision_history")
        register_alias(eid, f"revision {rev}", doc, ch, "revision_history")

    # 3. Discover additional physical/system nodes from diagrams & training slides
    extra_nodes = [
        ("COMP:AUX-RES", "Auxiliary Reservoir", "Auxiliary Reservoir", "training_slide_excerpt.pptx", "Line 4/5 peak-demand auxiliary reservoir (not in standard Operator Manual)"),
        ("COMP:MAIN-RES", "Main Reservoir", "Main Reservoir", "system_diagram_hydraulic.pdf", "Primary hydraulic fluid reservoir"),
        ("COMP:PRESS-CIRCUIT", "Press Circuit", "Press Circuit", "system_diagram_hydraulic.pdf", "Downstream industrial press hydraulic circuit"),
        ("COMP:KA1", "E-Stop Safety Relay KA1", "RELAY KA1", "system_diagram_electrical.png", "Emergency stop safety relay interfaced to PLC-03 I/O Rack"),
        ("COMP:J-14", "Connector J-14", "Connector J-14", "wiring_diagram.pdf", "Field wiring connector for HPU discharge pressure transducer (PS-04A)"),
        ("COMP:J-15", "Connector J-15", "Connector J-15", "wiring_diagram.pdf", "Field wiring connector for IV-21 solenoid"),
    ]
    for eid, cname, needle, file_hint, desc in extra_nodes:
        for ch in chunks.values():
            if file_hint in ch.rel_path and needle.lower() in ch.text.lower():
                doc = documents[ch.doc_id]
                if eid not in entities:
                    entities[eid] = CanonicalEntity(
                        entity_id=eid,
                        entity_type="component",
                        canonical_name=cname,
                        status="active",
                        description=desc,
                        provenance=[_make_prov(ch, doc, ch.text, ExtractionMethod.RULE_EXTRACTOR)],
                    )
                register_alias(eid, needle, doc, ch, "diagram_or_slide_node")
                break

    # 4. Cross-document alias discovery (normalized punctuation + explicit prose rules)
    for ch in chunks.values():
        doc = documents[ch.doc_id]
        txt = ch.text
        tl = txt.lower()

        # Detect P.S.04-A / PS-o4A variants via normalized pattern
        for m in re.finditer(r"\bP\.?\s*S\.?[-.]?[0oO]4[-.\s]?A\b", txt, re.I):
            surf = m.group(0)
            if "COMP:PS-04A" in entities:
                register_alias("COMP:PS-04A", surf, doc, ch, "punctuation_and_ocr_normalization")

        # Detect "hydraulic pack" / "the unit" in training slides (slide 2 explicitly aliases HPU)
        if "hydraulic pack" in tl and "COMP:HPU" in entities:
            register_alias("COMP:HPU", "hydraulic pack", doc, ch, "informal_slide_alias")
        if "hp unit" in tl and "COMP:HPU" in entities:
            register_alias("COMP:HPU", "HP unit", doc, ch, "cross_doc_alias")

        # Wiring diagram / electrical aliases
        if "terminal block tb-7" in tl and "COMP:TB-7" in entities:
            register_alias("COMP:TB-7", "Terminal Block TB-7", doc, ch, "wiring_diagram_label")
        if "maindisconnect" in tl.replace(" ", "") and "COMP:Q1" in entities:
            register_alias("COMP:Q1", "MAINDISCONNECT Q1", doc, ch, "electrical_diagram_ocr")
        if "control xfmr" in tl and "t1" in tl and "COMP:T1" in entities:
            register_alias("COMP:T1", "CONTROL XFMR T1 480:120V", doc, ch, "electrical_diagram_ocr")
        if "pressure xdcr" in tl and "COMP:PS-04A" in entities:
            if "wiring_diagram.pdf" in ch.rel_path:
                register_alias("COMP:PS-04A", "PRESSURE XDCR", doc, ch, "wiring_diagram_note_crossref")
                register_alias("COMP:PS-04A", "PRESSURE XDCR (field device)", doc, ch, "wiring_diagram_note_crossref")

        # Wiring diagram: IV-21 SOLENOID -> IV-21
        if "iv-21 solenoid" in tl and "COMP:IV-21" in entities:
            register_alias("COMP:IV-21", "IV-21 SOLENOID", doc, ch, "wiring_diagram_component_prefix")
        if "iv-21 valve driver" in tl and "COMP:IV-21" in entities:
            register_alias("COMP:IV-21", "IV-21 VALVE DRIVER", doc, ch, "electrical_diagram_driver")

        # Electrical diagram: PLC-03 I/O RACK -> PLC-03
        if "plc-03 i/o rack" in tl.replace(" ", "").lower() or "plc-03 i/o rack" in tl:
            if "COMP:PLC-03" in entities:
                register_alias("COMP:PLC-03", "PLC-03 I/O RACK", doc, ch, "electrical_diagram_subassembly")

        # Config export keys -> canonical entities
        if "configuration_export.json" in ch.rel_path:
            if "sensor_ps04a_threshold_bar" in txt and "COMP:PS-04A" in entities:
                register_alias("COMP:PS-04A", "sensor_ps04a", doc, ch, "config_key_prefix")
            if "sensor_ps40_" in txt and "COMP:PS-40" in entities:
                register_alias("COMP:PS-40", "sensor_ps40", doc, ch, "config_key_prefix")

    # 5. Explicit Non-Equivalence Guards (preventing catastrophic false merges!)
    def add_non_equiv(e1: str, e2: str, rel: str, reason: str, file_hint: str) -> None:
        if e1 not in entities or e2 not in entities:
            return
        prov: Optional[ProvenanceRef] = None
        for ch in chunks.values():
            if file_hint in ch.rel_path:
                prov = _make_prov(ch, documents[ch.doc_id], ch.text[:200], ExtractionMethod.RULE_EXTRACTOR)
                break
        if prov is None:
            return
        entities[e1].non_equivalences.append(
            NonEquivalenceRecord(other_entity_id=e2, relationship=rel, reason=reason, provenance=prov)
        )

    add_non_equiv(
        "COMP:PS-04",
        "COMP:PS-04A",
        "superseded_by",
        "PS-04A replaced PS-04 at software revision 3.2 (ECN-1042); PS-04A uses an updated signal conditioning circuit, is NOT form-fit-function compatible, and requires firmware >= 3.2.",
        "ECN-1042.pdf",
    )
    add_non_equiv(
        "COMP:PS-04A",
        "COMP:PS-04",
        "supersedes",
        "PS-04A replaced PS-04 effective software revision 3.2 (ECN-1042); PS-04A uses an updated signal conditioning circuit, is NOT form-fit-function compatible, and requires firmware >= 3.2.",
        "ECN-1042.pdf",
    )
    add_non_equiv(
        "COMP:PS-04",
        "COMP:PS-40",
        "distinct_component",
        "PS-04 is on the HPU discharge line (superseded); PS-40 is on Coolant Loop, Skid B. Explicitly marked unrelated despite edit distance 1.",
        "component_register.xlsx",
    )
    add_non_equiv(
        "COMP:PS-40",
        "COMP:PS-04",
        "distinct_component",
        "PS-40 is on Coolant Loop, Skid B, unrelated to HPU discharge sensor PS-04 / PS-04A.",
        "component_register.xlsx",
    )
    add_non_equiv(
        "COMP:PS-04A",
        "COMP:PS-40",
        "distinct_component",
        "PS-04A is on the HPU discharge line; PS-40 is on Coolant Loop, Skid B.",
        "configuration_export.json",
    )

    return entities, alias_index


def resolve_text_to_entity(text: str, alias_index: dict[str, str], entities: dict[str, CanonicalEntity]) -> Optional[str]:
    """Resolve an arbitrary surface string to a canonical entity ID using strict normalized lookup."""
    norm = normalize_tag(text)
    if norm in alias_index:
        return alias_index[norm]
    up = text.upper()
    if "24VDC" in up and "POWER" in up:
        return None  # Keep power supply nodes distinct from PLC-03 controller
    for tag, eid in [
        (r"\bTB-?7\b", "COMP:TB-7"),
        (r"\bQ1\b", "COMP:Q1"),
        (r"\bT1\b", "COMP:T1"),
        (r"\bKA1\b", "COMP:KA1"),
        (r"\bJ-?14\b", "COMP:J-14"),
        (r"\bJ-?15\b", "COMP:J-15"),
        (r"\bPLC-?03\b", "COMP:PLC-03"),
    ]:
        if re.search(tag, up) and eid in entities:
            return eid
    # Substring check only for multi-word descriptive aliases (>= 6 chars)
    for alias_norm, eid in alias_index.items():
        if len(alias_norm) >= 6 and alias_norm in norm:
            # Never cross-match PS04 vs PS40 vs PS04A
            if eid in {"COMP:PS-04", "COMP:PS-04A", "COMP:PS-40"}:
                continue
            return eid
    return None
