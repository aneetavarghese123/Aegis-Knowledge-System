"""Fact extraction and conflict detection package."""

from aegis_kg.extraction.conflict_detector import detect_conflicts
from aegis_kg.extraction.fact_extractor import extract_facts_and_gaps

__all__ = ["extract_facts_and_gaps", "detect_conflicts"]
