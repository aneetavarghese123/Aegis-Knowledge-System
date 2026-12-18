"""Tests for entity resolution, alias normalization, and non-equivalence guards."""

from pathlib import Path
from aegis_kg.resolution import normalize_tag
from aegis_kg.store import load_knowledge_store

STORE_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "knowledge_store.json"


def test_punctuation_and_ocr_normalization():
    assert normalize_tag("P.S.04-A") == "PS04A"
    assert normalize_tag("PS-o4A") == "PS04A"
    assert normalize_tag("PS-04") == "PS04"
    assert normalize_tag("PS-40") == "PS40"


def test_ps04_ps04a_and_ps40_are_distinct_entities():
    store = load_knowledge_store(STORE_PATH)
    assert "COMP:PS-04" in store.entities
    assert "COMP:PS-04A" in store.entities
    assert "COMP:PS-40" in store.entities

    ps04_ne = {ne.other_entity_id: ne.relationship for ne in store.entities["COMP:PS-04"].non_equivalences}
    assert ps04_ne.get("COMP:PS-04A") == "superseded_by"
    assert ps04_ne.get("COMP:PS-40") == "distinct_component"


def test_cross_document_aliases_resolved():
    store = load_knowledge_store(STORE_PATH)
    ps04a_aliases = {a.surface_form for a in store.entities["COMP:PS-04A"].aliases}
    assert "P.S.04-A" in ps04a_aliases
    assert "PRESSURE XDCR" in ps04a_aliases
    hpu_aliases = {a.surface_form.lower() for a in store.entities["COMP:HPU"].aliases}
    assert "hp unit" in hpu_aliases
    assert "hydraulic pack" in hpu_aliases
