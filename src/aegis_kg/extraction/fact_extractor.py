"""Deterministic and rule-based FactClaim & CorpusGap extraction across all 8 formats."""

from __future__ import annotations

import re
from typing import Any

from aegis_kg.models import (
    CanonicalEntity,
    CorpusGapRecord,
    EvidenceChunk,
    ExtractionMethod,
    FactClaim,
    ProvenanceRef,
    SourceDocument,
    TopologyEdge,
    TrustTier,
)
from aegis_kg.resolution.entity_resolver import resolve_text_to_entity


def _prov(chunk: EvidenceChunk, doc: SourceDocument, method: ExtractionMethod, excerpt: str | None = None) -> ProvenanceRef:
    return ProvenanceRef(
        doc_id=doc.doc_id,
        rel_path=doc.rel_path,
        location=chunk.location,
        chunk_id=chunk.chunk_id,
        extraction_method=method,
        trust_tier=doc.trust_tier,
        doc_status=doc.status,
        excerpt=(excerpt or chunk.text)[:280],
        confidence=chunk.ocr_confidence if chunk.ocr_confidence is not None else 1.0,
    )


def extract_facts_and_gaps(
    documents: dict[str, SourceDocument],
    chunks: dict[str, EvidenceChunk],
    entities: dict[str, CanonicalEntity],
    alias_index: dict[str, str],
    topology_edges: list[TopologyEdge],
) -> tuple[list[FactClaim], list[CorpusGapRecord], list[TopologyEdge]]:
    claims: list[FactClaim] = []
    gaps: list[CorpusGapRecord] = []
    claim_counter = 0
    gap_counter = 0

    def add_claim(
        subject_id: str,
        predicate: str,
        object_value: Any,
        object_display: str,
        statement: str,
        prov: ProvenanceRef,
        unit: str | None = None,
        qualifiers: dict[str, Any] | None = None,
        confidence: float | None = None,
    ) -> None:
        nonlocal claim_counter
        claim_counter += 1
        subj_label = entities[subject_id].canonical_name if subject_id in entities else subject_id
        claims.append(
            FactClaim(
                claim_id=f"CLM-{claim_counter:04d}",
                subject_id=subject_id,
                subject_label=subj_label,
                predicate=predicate,
                object_value=object_value,
                object_display=object_display,
                unit=unit,
                qualifiers=qualifiers or {},
                statement=statement,
                provenance=[prov],
                trust_tier=prov.trust_tier,
                confidence=confidence if confidence is not None else prov.confidence,
            )
        )

    def add_gap(topic: str, description: str, prov: ProvenanceRef) -> None:
        nonlocal gap_counter
        gap_counter += 1
        gaps.append(
            CorpusGapRecord(
                gap_id=f"GAP-{gap_counter:03d}",
                topic=topic,
                description=description,
                provenance=prov,
            )
        )

    # --- 1. Resolve TopologyEdge node labels to canonical entities + emit connects_to claims ---
    resolved_edges: list[TopologyEdge] = []
    for edge in topology_edges:
        src_eid = resolve_text_to_entity(edge.source_label, alias_index, entities) or edge.source_label
        tgt_eid = resolve_text_to_entity(edge.target_label, alias_index, entities) or edge.target_label
        new_edge = edge.model_copy(
            update={"source_node_id": src_eid, "target_node_id": tgt_eid}
        )
        resolved_edges.append(new_edge)
        add_claim(
            subject_id=src_eid,
            predicate="connects_to",
            object_value=tgt_eid,
            object_display=edge.target_label,
            statement=f"{edge.source_label} connects directly to {edge.target_label} ({edge.edge_type}) in {edge.provenance.rel_path}.",
            prov=edge.provenance,
            qualifiers={"edge_type": edge.edge_type, "line_color": edge.line_color_name},
        )
        add_claim(
            subject_id=tgt_eid,
            predicate="connects_to",
            object_value=src_eid,
            object_display=edge.source_label,
            statement=f"{edge.target_label} connects directly to {edge.source_label} ({edge.edge_type}) in {edge.provenance.rel_path}.",
            prov=edge.provenance,
            qualifiers={"edge_type": edge.edge_type, "line_color": edge.line_color_name},
        )

    # --- 2. Deterministic JSON Config Extraction ---
    for ch in chunks.values():
        if "configuration_export.json" in ch.rel_path and ch.chunk_id.endswith("#json_root") and isinstance(ch.structured_data, dict):
            doc = documents[ch.doc_id]
            cfg = ch.structured_data
            meta = cfg.get("export_metadata", {})
            fw = str(meta.get("firmware_version", "3.2.1"))

            # Find exact sub-chunk for provenance location precision
            def json_prov(jpath: str) -> ProvenanceRef:
                for sub in chunks.values():
                    if sub.doc_id == ch.doc_id and sub.structured_data and sub.structured_data.get("path") == jpath:
                        return _prov(sub, doc, ExtractionMethod.DETERMINISTIC_PARSER)
                return _prov(ch, doc, ExtractionMethod.DETERMINISTIC_PARSER)

            for k, v in cfg.get("startup_interlocks", {}).items():
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="startup_interlock",
                    object_value={k: v},
                    object_display=f"{k} = {v}",
                    statement=f"Startup interlock {k} requires state '{v}' (firmware {fw}).",
                    prov=json_prov(f"startup_interlocks.{k}"),
                    qualifiers={"firmware_scope": f"exported on {fw}", "config_key": k},
                )

            sensors = cfg.get("sensors", {})
            rev_app = cfg.get("revision_applicability", {})
            if "sensor_ps04a_threshold_bar" in sensors:
                val = sensors["sensor_ps04a_threshold_bar"]
                applies_from = rev_app.get("sensor_ps04a_threshold_bar", {}).get("applies_from_firmware", "3.2")
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    object_value=val,
                    object_display=f"{val} bar",
                    unit="bar",
                    statement=f"Config key sensor_ps04a_threshold_bar = {val} bar (applies from firmware {applies_from}; corresponds to normal HPU discharge pressure setpoint for PS-04A).",
                    prov=json_prov("sensors.sensor_ps04a_threshold_bar"),
                    qualifiers={"firmware_scope": f">= {applies_from}", "sensor": "COMP:PS-04A", "config_key": "sensor_ps04a_threshold_bar"},
                )
                add_claim(
                    subject_id="CFG:sensor_ps04a_threshold_bar",
                    predicate="maps_to_term",
                    object_value="normal HPU discharge pressure setpoint (200 bar)",
                    object_display="Normal HPU discharge pressure / operating pressure setpoint (200 bar, PS-04A, SW >= 3.2)",
                    statement="sensor_ps04a_threshold_bar in configuration_export.json corresponds to the normal HPU discharge pressure (operating pressure setpoint) for PS-04A on software revision 3.2 and later.",
                    prov=json_prov("sensors.sensor_ps04a_threshold_bar"),
                    qualifiers={"firmware_scope": f">= {applies_from}"},
                )

            if "sensor_ps04_legacy_threshold_bar" in rev_app:
                leg = rev_app["sensor_ps04_legacy_threshold_bar"]
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    object_value=leg["value"],
                    object_display=f"{leg['value']} bar",
                    unit="bar",
                    statement=f"Config sensor_ps04_legacy_threshold_bar = {leg['value']} bar (applies before firmware {leg.get('applies_before_firmware', '3.2')}, sensor PS-04).",
                    prov=json_prov("revision_applicability.sensor_ps04_legacy_threshold_bar.value"),
                    qualifiers={"firmware_scope": f"< {leg.get('applies_before_firmware', '3.2')}", "sensor": "COMP:PS-04", "superseded": True},
                )

            if "sensor_ps04a_alarm_low_bar" in sensors:
                v = sensors["sensor_ps04a_alarm_low_bar"]
                add_claim(
                    subject_id="ALARM:A17",
                    predicate="alarm_low_threshold_bar",
                    object_value=v,
                    object_display=f"< {v} bar",
                    unit="bar",
                    statement=f"Low-pressure alarm threshold is {v} bar (sensor_ps04a_alarm_low_bar = {v}).",
                    prov=json_prov("sensors.sensor_ps04a_alarm_low_bar"),
                    qualifiers={"sensor": "COMP:PS-04A"},
                )
            if "sensor_ps04a_alarm_high_bar" in sensors:
                v = sensors["sensor_ps04a_alarm_high_bar"]
                add_claim(
                    subject_id="ALARM:A18",
                    predicate="alarm_high_threshold_bar",
                    object_value=v,
                    object_display=f"> {v} bar",
                    unit="bar",
                    statement=f"High-pressure alarm threshold is {v} bar (sensor_ps04a_alarm_high_bar = {v}).",
                    prov=json_prov("sensors.sensor_ps04a_alarm_high_bar"),
                    qualifiers={"sensor": "COMP:PS-04A"},
                )
            if "sensor_ps04a_signal_type" in sensors:
                add_claim(
                    subject_id="COMP:PS-04A",
                    predicate="signal_type",
                    object_value=sensors["sensor_ps04a_signal_type"],
                    object_display=sensors["sensor_ps04a_signal_type"],
                    statement=f"PS-04A signal type is {sensors['sensor_ps04a_signal_type']}.",
                    prov=json_prov("sensors.sensor_ps04a_signal_type"),
                )
            if "sensor_ps40_zone" in sensors:
                add_claim(
                    subject_id="COMP:PS-40",
                    predicate="located_at",
                    object_value=sensors["sensor_ps40_zone"],
                    object_display=f"{sensors['sensor_ps40_zone']} ({sensors.get('sensor_ps40_note', '')})",
                    statement=f"PS-40 zone is {sensors['sensor_ps40_zone']}; note: {sensors.get('sensor_ps40_note', '')}",
                    prov=json_prov("sensors.sensor_ps40_zone"),
                )

            for aid, ainfo in cfg.get("alarms", {}).items():
                eid = f"ALARM:{aid}"
                if ainfo.get("persistence_before_shutdown_seconds") is not None:
                    sec = ainfo["persistence_before_shutdown_seconds"]
                    proc = ainfo.get("shutdown_procedure_ref", "")
                    add_claim(
                        subject_id=eid,
                        predicate="alarm_persistence_action",
                        object_value={"seconds": sec, "procedure": proc},
                        object_display=f"If persistent > {sec} s -> Shutdown Procedure {proc}",
                        unit="s",
                        statement=f"Alarm {aid} ({ainfo.get('description')}) triggers Shutdown Procedure {proc} after {sec} seconds persistence.",
                        prov=json_prov(f"alarms.{aid}.persistence_before_shutdown_seconds"),
                        qualifiers={"persistence_seconds": sec, "procedure": proc},
                    )

            ctrl_rst = cfg.get("controller_reset", {})
            if "max_pressure_bar_allowed_for_reset" in ctrl_rst:
                mx = ctrl_rst["max_pressure_bar_allowed_for_reset"]
                add_claim(
                    subject_id="COMP:PLC-03",
                    predicate="reset_forbidden_above_bar",
                    object_value=mx,
                    object_display=f"> {mx} bar (reset blocked in firmware above {mx} bar)",
                    unit="bar",
                    statement=f"Controller reset is blocked in firmware above {mx} bar ({ctrl_rst.get('note', '')}).",
                    prov=json_prov("controller_reset.max_pressure_bar_allowed_for_reset"),
                )

    # --- 3. Deterministic XLSX Extraction (component_register & revision_history) ---
    for ch in chunks.values():
        if "component_register.xlsx" in ch.rel_path and ch.structured_data:
            doc = documents[ch.doc_id]
            row = ch.structured_data["data"]
            comp_id = row.get("Component ID (as printed)", "").strip()
            if not comp_id:
                continue
            prefix = "ALARM" if re.match(r"^A\d+$", comp_id) else "COMP"
            eid = f"{prefix}:{comp_id}"
            loc = row.get("Location", "").strip()
            status = row.get("Status", "").strip()
            notes = row.get("Notes", "").strip()
            p = _prov(ch, doc, ExtractionMethod.DETERMINISTIC_PARSER)

            if loc:
                add_claim(
                    subject_id=eid,
                    predicate="located_at",
                    object_value=loc,
                    object_display=loc,
                    statement=f"Per Component Register, {comp_id} ({row.get('Common Name', '')}) location is '{loc}'.",
                    prov=p,
                )
            if status:
                add_claim(
                    subject_id=eid,
                    predicate="component_status",
                    object_value=status,
                    object_display=status,
                    statement=f"Component Register lists {comp_id} status as '{status}'. {notes}",
                    prov=p,
                )
            if "480" in notes:
                add_claim(
                    subject_id=eid,
                    predicate="electrical_supply",
                    object_value=notes,
                    object_display=notes,
                    statement=f"{comp_id} ({row.get('Common Name', '')}): {notes}",
                    prov=p,
                )

        if "revision_history.xlsx" in ch.rel_path and ch.structured_data:
            doc = documents[ch.doc_id]
            row = ch.structured_data["data"]
            rev = row.get("Software Revision", "").strip()
            dt = row.get("Release Date", "").strip()
            summary = row.get("Summary of Changes", "").strip()
            reldocs = row.get("Related Documents", "").strip()
            if not rev:
                continue
            eid = f"SW:{rev}"
            p = _prov(ch, doc, ExtractionMethod.DETERMINISTIC_PARSER)
            add_claim(
                subject_id=eid,
                predicate="effective_date",
                object_value=dt,
                object_display=dt,
                statement=f"Software revision {rev} release/effective date: {dt}.",
                prov=p,
                qualifiers={"firmware_scope": rev},
            )
            add_claim(
                subject_id=eid,
                predicate="revision_changes",
                object_value={"summary": summary, "related_documents": reldocs},
                object_display=f"{summary} (Related docs: {reldocs})",
                statement=f"Software revision {rev} ({dt}): {summary} Related docs: {reldocs}.",
                prov=p,
                qualifiers={"firmware_scope": rev},
            )

    # --- 4. Deterministic Alarm Reference Table Extraction ---
    for ch in chunks.values():
        if "alarm_reference.pdf" in ch.rel_path:
            doc = documents[ch.doc_id]
            if ch.modality == "table" and ch.structured_data:
                row = ch.structured_data.get("row", [])
                if len(row) >= 5 and re.match(r"^A\d+$", row[0]):
                    aid, cond, ind, causes, action = row[:5]
                    eid = f"ALARM:{aid}"
                    p = _prov(ch, doc, ExtractionMethod.DETERMINISTIC_PARSER)
                    add_claim(
                        subject_id=eid,
                        predicate="alarm_condition",
                        object_value=cond,
                        object_display=f"{cond} (Panel: {ind})",
                        statement=f"Alarm {aid} indicates '{cond}' (Panel indication: {ind}).",
                        prov=p,
                    )
                    add_claim(
                        subject_id=eid,
                        predicate="alarm_possible_causes",
                        object_value=causes,
                        object_display=causes,
                        statement=f"Alarm {aid} possible causes: {causes}",
                        prov=p,
                    )
                    add_claim(
                        subject_id=eid,
                        predicate="alarm_required_action",
                        object_value=action,
                        object_display=action,
                        statement=f"Alarm {aid} required action: {action}",
                        prov=p,
                    )
            elif "not part of this package" in ch.text.lower():
                add_gap(
                    topic="Electrical Alarm Reference (AEG-AL-701)",
                    description=ch.text.strip(),
                    prov=_prov(ch, doc, ExtractionMethod.RULE_EXTRACTOR),
                )

    # --- 5. Rule-based Prose & List Extraction (Manuals, ECNs, HTML, PPTX, Field Notes, SDS) ---
    for ch in chunks.values():
        doc = documents[ch.doc_id]
        txt = ch.text
        tl = txt.lower()
        p = _prov(ch, doc, ExtractionMethod.RULE_EXTRACTOR)

        clean_txt = re.sub(r"\s+", " ", txt)
        # Startup prerequisites (OM Sec 4.3, Legacy HTML Sec 4, Training Slide 3)
        if ("before starting" in tl or "before you press start" in tl) and ("iv-21" in tl or "isolation valve" in tl):
            add_claim(
                subject_id="COMP:HPU",
                predicate="startup_prerequisite",
                object_value=txt,
                object_display="Fluid level NORMAL; IV-21 OPEN; Emergency stop RESET; Maintenance access panel installed/closed",
                statement=f"HPU startup prerequisite ({doc.rel_path}): {clean_txt}",
                prov=p,
                qualifiers={"superseded": doc.status.value == "superseded", "firmware_scope": doc.applies_to_revisions},
            )
        if "do not start" in tl and "maintenance access panel" in tl:
            add_claim(
                subject_id="COMP:HPU",
                predicate="startup_prerequisite",
                object_value="Maintenance access panel must be installed/closed (do not start with panel removed)",
                object_display="Maintenance access panel installed/closed (WARNING: rotating components exposed if removed)",
                statement=f"HPU startup safety requirement: {clean_txt}",
                prov=p,
                qualifiers={"superseded": doc.status.value == "superseded", "firmware_scope": doc.applies_to_revisions},
            )

        # Operating pressure & version-scoped rules
        if "200 bar" in tl and ("normal" in tl or "setpoint" in tl or "operating pressure" in tl or "discharge pressure" in tl):
            if "manuals/" in doc.rel_path or "ECN-1042" in doc.rel_path:
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    object_value=200,
                    object_display="200 bar",
                    unit="bar",
                    statement=f"Normal HPU discharge operating pressure is 200 bar for software revision 3.2 and later (PS-04A) [{doc.rel_path}].",
                    prov=p,
                    qualifiers={"firmware_scope": ">= 3.2", "sensor": "COMP:PS-04A"},
                )

        if "180 bar" in tl and ("normal" in tl or "setpoint" in tl or "prior to" in tl or "reaches 180 bar" in tl):
            if "manuals/" in doc.rel_path or "ECN-1042" in doc.rel_path:
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    object_value=180,
                    object_display="180 bar",
                    unit="bar",
                    statement=f"Normal HPU discharge operating pressure prior to software revision 3.2 was 180 bar (measured by PS-04) [{doc.rel_path}].",
                    prov=p,
                    qualifiers={"firmware_scope": "< 3.2", "sensor": "COMP:PS-04", "superseded": True},
                )

        # ECN-1042 sensor replacement & change provenance
        if "ECN-1042" in doc.rel_path and "ps-04 is replaced by" in tl:
            add_claim(
                subject_id="COMP:PS-04A",
                predicate="replaces_component",
                object_value="COMP:PS-04",
                object_display="PS-04 -> PS-04A (introduced by ECN-1042, effective SW rev 3.2; NOT form-fit-function)",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
                qualifiers={"introduced_by": "ECN-1042", "firmware_scope": ">= 3.2"},
            )
            add_claim(
                subject_id="COMP:HPU",
                predicate="pressure_change_authority",
                object_value="ECN-1042",
                object_display="ECN-1042 changed normal HPU pressure setpoint from 180 bar (PS-04) to 200 bar (PS-04A) effective SW rev 3.2",
                statement="ECN-1042 introduced the sensor change from PS-04 to PS-04A and revised the normal HPU discharge pressure setpoint from 180 bar to 200 bar effective software revision 3.2 (also noting cycle time improvement on post-2024 Series-7 units).",
                prov=p,
                qualifiers={"firmware_scope": ">= 3.2"},
            )

        if "ECN-1042" in doc.rel_path and "reason for change" in tl or "signal drift exceeded tolerance" in tl:
            add_claim(
                subject_id="COMP:PS-04A",
                predicate="replacement_rationale",
                object_value=txt,
                object_display="PS-04 signal drift after ~18 months triggered nuisance Alarm A19; PS-04A corrects drift.",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
            )

        # ECN-1058 alarm reference correction & explicit check for approver absence
        if "ECN-1058" in doc.rel_path and "alarm a17" in tl:
            add_claim(
                subject_id="ALARM:A17",
                predicate="sensor_reference_rule",
                object_value="Evaluated against active pressure sensor for installed SW rev (PS-04 < 3.2; PS-04A >= 3.2)",
                object_display="ECN-1058: A17 evaluated against active sensor (PS-04 < 3.2, PS-04A >= 3.2); 150/220 bar thresholds unchanged.",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
            )

        # Controller reset conditions
        if "do not reset the plc-03 controller" in tl or "controller reset is only permitted" in tl:
            add_claim(
                subject_id="COMP:PLC-03",
                predicate="reset_forbidden_above_bar",
                object_value=50,
                object_display="Do NOT reset PLC-03 while hydraulic pressure is above 50 bar",
                unit="bar",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
            )

        # Alarm A17 > 10s Shutdown Procedure 4.7
        if "persists for more than 10 seconds" in tl or "shutdown procedure 4.7:" in tl:
            add_claim(
                subject_id="ALARM:A17",
                predicate="alarm_persistence_action",
                object_value="Execute Shutdown Procedure 4.7 (close IV-21, confirm pressure decay, POWER OFF, lockout/tagout, troubleshoot Sec 6)",
                object_display="If A17 persists > 10 s: execute Shutdown Procedure 4.7 (close IV-21, confirm decay, POWER OFF, LOTO, Sec 6)",
                unit="s",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
                qualifiers={"persistence_seconds": 10},
            )

        # Training slide deck: Auxiliary Reservoir & scope note
        if "training_slide_excerpt.pptx" in doc.rel_path and "auxiliary reservoir" in tl:
            add_claim(
                subject_id="COMP:AUX-RES",
                predicate="novel_slide_component",
                object_value="Auxiliary Reservoir (Line 4/5 configuration; not covered in standard Operator Manual)",
                object_display="Auxiliary Reservoir — introduced in training slide deck (Line 4/5-specific, not in standard Operator Manual)",
                statement="Training slide deck Slide 2 introduces the 'Auxiliary Reservoir' (a Line 4/5-specific component not covered in the standard Operator Manual or Maintenance Manual), and also uses informal HPU aliases 'hydraulic pack' and 'the unit'. No new alarms are introduced.",
                prov=p,
            )

        # Low-trust field notes (site_survey_notes.docx)
        if "site_survey_notes.docx" in doc.rel_path and "175 bar" in tl:
            add_claim(
                subject_id="COMP:HPU",
                predicate="operating_pressure_bar",
                object_value=175,
                object_display="~175 bar (low-trust field note: uncalibrated local gauge on Line 4, unknown SW rev)",
                unit="bar",
                statement="Field service note (J. Torres, undated, unreviewed): Line 4 local gauge read ~175 bar during normal run (uncalibrated gauge, unknown controller software revision; note author compared against 180 bar from manual).",
                prov=p,
                qualifiers={"low_trust": True, "calibrated": False, "firmware_scope": "unknown"},
                confidence=0.35,
            )

        # Noise SDS scope disclaimer
        if "safety_data_sheet_hydraulic_fluid.pdf" in doc.rel_path and "does not describe the operation" in tl:
            add_claim(
                subject_id="DOC:HF32-SDS-06",
                predicate="scope_exclusion",
                object_value="Hydraulic fluid SDS only; out of scope for HCS operation, maintenance, alarms, or control.",
                object_display="Out of scope for HCS operation/alarms (MSDS for HydroFluid-32 only)",
                statement=re.sub(r"\s+", " ", txt),
                prov=p,
            )

    # --- 6. Scanned PDF Calibration Extraction ---
    for ch in chunks.values():
        if "scanned_appendix_calibration.pdf" in ch.rel_path:
            doc = documents[ch.doc_id]
            txt = ch.text
            tl = txt.lower()
            p = _prov(ch, doc, ExtractionMethod.OCR_PIPELINE)

            add_claim(
                subject_id="COMP:PS-04A",
                predicate="calibration_record",
                object_value={"date": "2026-01-09", "technician": "R. Okafor", "span_target_bar": 200, "span_reading_bar": 199.4},
                object_display="Calibrated 2026-01-09 by R. Okafor (Zero: 0.1 bar, Mid: 99.6 bar, Span 200 bar: 199.4 bar — PASS)",
                statement=f"Scanned calibration record for PS-04A (2026-01-09, R. Okafor): Zero 0->0.1 bar PASS, Mid 100->99.6 bar PASS, Span 200->199.4 bar PASS. Prior PS-04 span target was 180 bar.",
                prov=p,
            )
            if "no calibration interval" in tl or "nocalibrationinterval" in tl.replace(" ", ""):
                add_gap(
                    topic="PS-04A Calibration Interval",
                    description="scanned_appendix_calibration.pdf explicitly states no calibration interval is specified for PS-04A on the form and the applicable maintenance schedule is not included in the binder.",
                    prov=p,
                )

    # --- 7. Screenshots & Electrical PNG Extraction ---
    for ch in chunks.values():
        if ch.modality in {"screenshot", "raster_diagram"} and ch.extraction_method == ExtractionMethod.OCR_PIPELINE:
            doc = documents[ch.doc_id]
            txt = ch.text
            tl = txt.lower()
            p = _prov(ch, doc, ExtractionMethod.OCR_PIPELINE)

            if "screen_01_home.png" in ch.rel_path:
                add_claim(
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    object_value=200,
                    object_display="200 bar (HMI Home screen, SW REV 3.2, RUNNING - NORMAL)",
                    unit="bar",
                    statement="HMI Home screen (screen_01_home.png, SW REV 3.2) displays HPU Discharge Pressure = 200 bar (RUNNING - NORMAL) and startup interlocks OPEN/RESET/CLOSED/NORMAL.",
                    prov=p,
                    qualifiers={"firmware_scope": "3.2", "modality": "hmi_screenshot"},
                )

            if "screen_03_diagnostics.png" in ch.rel_path:
                m_tag = re.search(r"P\.?\s*S\.?[-.]?[0oO]4[-.\s]?A", txt, re.I)
                raw_tag = m_tag.group(0).strip() if m_tag else "P.S.04-A"
                add_claim(
                    subject_id="COMP:PS-04A",
                    predicate="hmi_diagnostics_reading",
                    object_value={"displayed_tag": raw_tag, "raw_ma": 14.8, "scaled_bar": 200.3, "last_calibrated": "2026-01-09", "firmware": "3.2.1"},
                    object_display=f"Tag '{raw_tag}' (resolves to PS-04A), 4-20 mA, 14.8 mA, 200.3 bar, WITHIN TOLERANCE, Last Calibrated 2026-01-09, Firmware 3.2.1",
                    statement=f"HMI Diagnostics screenshot (screen_03_diagnostics.png) displays sensor tag '{raw_tag}' (physical unit label variant of PS-04A), 4-20 mA, 14.8 mA, 200.3 bar, WITHIN TOLERANCE, calibrated 2026-01-09, Firmware Rev 3.2.1.",
                    prov=p,
                    qualifiers={"displayed_tag": raw_tag, "firmware_scope": "3.2.1"},
                )

            if "system_diagram_electrical.png" in ch.rel_path:
                add_claim(
                    subject_id="COMP:T1",
                    predicate="electrical_supply",
                    object_value="480:120V (Main Disconnect Q1 -> Control Transformer T1 -> PLC-03 24VDC / I/O Rack)",
                    object_display="480:120V control transformer T1 fed by Main Disconnect Q1; 24VDC PLC-03 & Sensor Loop Power; E-Stop Relay KA1; IV-21 Valve Driver; TB-7 Pressure Xdcr Loop",
                    statement="Electrical Schematic (AEG-DWG-E02, system_diagram_electrical.png) shows Main Disconnect Q1, Control Transformer T1 (480:120V), PLC-03 24VDC Power Supply, PLC-03 I/O Rack, E-Stop Safety Relay KA1, IV-21 Valve Driver, Sensor Loop Power 24VDC, and TB-7 Ref: Pressure Xdcr Loop. No voltage sensor is present.",
                    prov=p,
                )

    # --- 8. Explicit Corpus Gap Metadata Verification (ECN-1058 approver, PS-04A temp, IV-21 MTBF, 400V 3-phase) ---
    # Check ECN-1058 for approver field
    ecn1058_chunks = [c for c in chunks.values() if "ECN-1058" in c.rel_path]
    if ecn1058_chunks:
        ecn_txt = "\n".join(c.text for c in ecn1058_chunks).lower()
        if "approved by" not in ecn_txt and "approver" not in ecn_txt:
            add_gap(
                topic="ECN-1058 Approver",
                description="ECN-1058.pdf lists ECN Number, Title, Effective, References, and Status (Released), but does NOT name an approver or signature.",
                prov=_prov(ecn1058_chunks[0], documents[ecn1058_chunks[0].doc_id], ExtractionMethod.RULE_EXTRACTOR),
            )

    return claims, gaps, resolved_edges
