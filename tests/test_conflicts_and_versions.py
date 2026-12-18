"""Tests for explicit conflict detection, version scoping, and trust tiers."""

from pathlib import Path
from aegis_kg.models import DocStatus, TrustTier
from aegis_kg.store import load_knowledge_store

STORE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "knowledge_store.json"


def test_trust_tiers_and_supersession():
    store = load_knowledge_store(STORE_PATH)
    legacy = store.documents["DOC:manuals/legacy_manual_v1.html"]
    assert legacy.status == DocStatus.SUPERSEDED
    field = store.documents["DOC:low_trust/site_survey_notes.docx"]
    assert field.trust_tier == TrustTier.T4_LOW_TRUST_FIELD
    sds = store.documents["DOC:noise/safety_data_sheet_hydraulic_fluid.pdf"]
    assert sds.trust_tier == TrustTier.T5_NOISE_OUT_OF_SCOPE


def test_version_evolution_and_low_trust_conflicts_explicit():
    store = load_knowledge_store(STORE_PATH)
    ctypes = {c.conflict_type for c in store.conflicts}
    assert "version_evolution" in ctypes
    assert "low_trust_contradiction" in ctypes
    assert any("180 bar" in c.summary and "200 bar" in c.summary for c in store.conflicts)
    assert any("175 bar" in c.summary for c in store.conflicts)
