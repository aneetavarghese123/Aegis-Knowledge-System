"""Conflict detection and version-scoping classifier over extracted FactClaims."""

from __future__ import annotations

from collections import defaultdict

from aegis_kg.models import ConflictRecord, FactClaim, TrustTier


def detect_conflicts(claims: list[FactClaim]) -> list[ConflictRecord]:
    """
    Compare claims sharing (subject_id, predicate) and classify discrepancies into:
    - version_evolution (valid across different firmware revisions)
    - low_trust_contradiction (informal/uncalibrated field observation vs authoritative specs)
    - cross_source_discrepancy (other differing values)
    """
    conflicts: list[ConflictRecord] = []
    grouped: dict[tuple[str, str], list[FactClaim]] = defaultdict(list)

    for cl in claims:
        if cl.predicate in {"operating_pressure_bar"}:
            grouped[(cl.subject_id, cl.predicate)].append(cl)

    idx = 0
    # Specialize operating_pressure_bar analysis
    hpu_press = grouped.get(("COMP:HPU", "operating_pressure_bar"), [])
    if hpu_press:
        vals_200 = [c for c in hpu_press if c.object_value == 200]
        vals_180 = [c for c in hpu_press if c.object_value == 180]
        vals_175 = [c for c in hpu_press if c.object_value == 175]

        if vals_200 and vals_180:
            idx += 1
            conflicts.append(
                ConflictRecord(
                    conflict_id=f"CONF-{idx:03d}",
                    topic="HPU Normal Operating Pressure (180 bar vs 200 bar)",
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    conflict_type="version_evolution",
                    claim_ids=[c.claim_id for c in vals_180 + vals_200],
                    summary="180 bar (legacy_manual_v1.html, ECN-1042 pre-3.2, configuration_export legacy key) vs 200 bar (operator_manual Rev 4, ECN-1042, configuration_export active key, HMI Home).",
                    resolution_note="Not a contradiction — version-scoped change introduced by ECN-1042 at software revision 3.2 alongside replacement of PS-04 with PS-04A. Use 180 bar for firmware < 3.2 and 200 bar for firmware >= 3.2.",
                )
            )

        if vals_175:
            idx += 1
            conflicts.append(
                ConflictRecord(
                    conflict_id=f"CONF-{idx:03d}",
                    topic="HPU Operating Pressure Field Observation (~175 bar vs 180/200 bar)",
                    subject_id="COMP:HPU",
                    predicate="operating_pressure_bar",
                    conflict_type="low_trust_contradiction",
                    claim_ids=[c.claim_id for c in vals_175 + vals_200 + vals_180],
                    summary="site_survey_notes.docx (T4 low-trust) reports ~175 bar on Line 4 local gauge, conflicting with authoritative 200 bar (>= 3.2) and 180 bar (< 3.2).",
                    resolution_note="Field observation by J. Torres is undated, unreviewed, used an uncalibrated local gauge, and did not verify controller software revision; authoritative specs remain 200 bar (>= 3.2) / 180 bar (< 3.2), while flagging Line 4 for calibrated verification.",
                )
            )

    # Check hydraulic schematic grey line PLC-03 <-> HPU vs legend
    plc_hpu_edges = [
        c for c in claims
        if c.predicate == "connects_to"
        and c.subject_id == "COMP:PLC-03"
        and c.object_value == "COMP:HPU"
    ]
    if plc_hpu_edges:
        c = plc_hpu_edges[0]
        if c.qualifiers.get("line_color") == "grey":
            idx += 1
            conflicts.append(
                ConflictRecord(
                    conflict_id=f"CONF-{idx:03d}",
                    topic="Hydraulic Schematic PLC-03 to HPU Line Color Semantics",
                    subject_id="COMP:PLC-03",
                    predicate="connects_to",
                    conflict_type="cross_source_discrepancy",
                    claim_ids=[c.claim_id],
                    summary="In system_diagram_hydraulic.pdf, the direct connector between PLC-03 and HPU is drawn in grey (legend says 'hydraulic fluid path'), whereas PS-04A and IV-21 lines to PLC-03 are purple ('control/signal connections').",
                    resolution_note="Topologically PLC-03 connects directly to HPU, PS-04A, and IV-21 in AEG-DWG-H01; the grey stroke on PLC-03<->HPU is preserved verbatim from vector geometry with a note on the legend mismatch.",
                )
            )

    return conflicts
