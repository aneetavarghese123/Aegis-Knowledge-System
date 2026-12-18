"""Intermediate Knowledge Representation (IKR) schema for Aegis Series-7 HCS."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class TrustTier(str, Enum):
    T1_AUTHORITATIVE_ECN = "T1_authoritative_ecn"
    T1_AUTHORITATIVE_REF = "T1_authoritative_ref"
    T2_OFFICIAL_MANUAL = "T2_official_manual"
    T3_DERIVED_OR_UNCONTROLLED = "T3_derived_or_uncontrolled"
    T4_LOW_TRUST_FIELD = "T4_low_trust_field"
    T5_NOISE_OUT_OF_SCOPE = "T5_noise_out_of_scope"


TRUST_RANK: dict[TrustTier, int] = {
    TrustTier.T1_AUTHORITATIVE_ECN: 1,
    TrustTier.T1_AUTHORITATIVE_REF: 1,
    TrustTier.T2_OFFICIAL_MANUAL: 2,
    TrustTier.T3_DERIVED_OR_UNCONTROLLED: 3,
    TrustTier.T4_LOW_TRUST_FIELD: 4,
    TrustTier.T5_NOISE_OUT_OF_SCOPE: 5,
}


class DocStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    UNCONTROLLED = "uncontrolled"
    LOW_TRUST = "low_trust"
    NOISE = "noise"


class ExtractionMethod(str, Enum):
    DETERMINISTIC_PARSER = "deterministic_parser"
    VECTOR_GEOMETRY = "vector_geometry"
    OCR_PIPELINE = "ocr_pipeline"
    CV_TOPOLOGY = "cv_topology"
    RULE_EXTRACTOR = "rule_extractor"


class SourceDocument(BaseModel):
    doc_id: str
    rel_path: str
    file_format: str
    doc_code: Optional[str] = None
    doc_revision: Optional[str] = None
    trust_tier: TrustTier
    trust_rank: int
    status: DocStatus
    applies_to_revisions: str = "unspecified"
    title: str = ""
    notes: str = ""
    file_size_bytes: int = 0
    unit_count: int = 0
    ingestion_warnings: list[str] = Field(default_factory=list)


class EvidenceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    rel_path: str
    location: str
    modality: str  # text, table, vector_diagram, raster_diagram, screenshot, scan_ocr, json, spreadsheet
    extraction_method: ExtractionMethod
    text: str
    structured_data: Optional[Any] = None
    bbox: Optional[list[float]] = None
    ocr_confidence: Optional[float] = None
    trust_tier: TrustTier


class ProvenanceRef(BaseModel):
    doc_id: str
    rel_path: str
    location: str
    chunk_id: str
    extraction_method: ExtractionMethod
    trust_tier: TrustTier
    doc_status: DocStatus
    excerpt: str
    confidence: float = 1.0


class AliasRecord(BaseModel):
    surface_form: str
    normalized_form: str
    source_doc_id: str
    location: str
    match_rule: str


class NonEquivalenceRecord(BaseModel):
    other_entity_id: str
    relationship: str  # superseded_by, supersedes, distinct_component
    reason: str
    provenance: ProvenanceRef


class CanonicalEntity(BaseModel):
    entity_id: str
    entity_type: str  # component, alarm, document, software_revision, config_key, system_node
    canonical_name: str
    aliases: list[AliasRecord] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    status: str = "active"
    firmware_scope: str = "all"
    description: str = ""
    non_equivalences: list[NonEquivalenceRecord] = Field(default_factory=list)
    provenance: list[ProvenanceRef] = Field(default_factory=list)


class FactClaim(BaseModel):
    claim_id: str
    subject_id: str
    subject_label: str
    predicate: str
    object_value: Any
    object_display: str
    unit: Optional[str] = None
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    statement: str
    provenance: list[ProvenanceRef] = Field(default_factory=list)
    trust_tier: TrustTier
    confidence: float = 1.0


class TopologyEdge(BaseModel):
    edge_id: str
    source_node_id: str
    source_label: str
    target_node_id: str
    target_label: str
    edge_type: str
    line_color_rgb: Optional[list[float]] = None
    line_color_name: Optional[str] = None
    directed: bool = False
    provenance: ProvenanceRef


class ConflictRecord(BaseModel):
    conflict_id: str
    topic: str
    subject_id: str
    predicate: str
    conflict_type: str  # version_evolution, low_trust_contradiction, uncontrolled_corroboration, cross_source_discrepancy
    claim_ids: list[str]
    summary: str
    resolution_note: str


class CorpusGapRecord(BaseModel):
    gap_id: str
    topic: str
    description: str
    provenance: ProvenanceRef


class IngestionStats(BaseModel):
    total_files_discovered: int
    total_files_ingested: int
    formats_ingested: dict[str, int] = Field(default_factory=dict)
    total_chunks: int = 0
    total_entities: int = 0
    total_claims: int = 0
    total_topology_edges: int = 0
    total_conflicts: int = 0
    total_explicit_gaps: int = 0
    ocr_chunks_count: int = 0
    mean_ocr_confidence: Optional[float] = None


class KnowledgeStore(BaseModel):
    schema_version: str = "1.0.0"
    created_at: str
    dataset_root: str
    documents: dict[str, SourceDocument] = Field(default_factory=dict)
    chunks: dict[str, EvidenceChunk] = Field(default_factory=dict)
    entities: dict[str, CanonicalEntity] = Field(default_factory=dict)
    claims: list[FactClaim] = Field(default_factory=list)
    topology_edges: list[TopologyEdge] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    explicit_gaps: list[CorpusGapRecord] = Field(default_factory=list)
    stats: Optional[IngestionStats] = None


class QueryStatus(str, Enum):
    ANSWERED = "answered"
    VERSION_CONDITIONAL = "version_conditional"
    ANSWERED_WITH_CONFLICTS = "answered_with_conflicts"
    PARTIALLY_DETERMINED = "partially_determined"
    UNDETERMINED = "undetermined"


class QueryResponse(BaseModel):
    query: str
    answer: str
    status: QueryStatus
    confidence_score: float
    confidence_label: str  # high, medium, low, none
    claims_used: list[FactClaim] = Field(default_factory=list)
    evidence: list[ProvenanceRef] = Field(default_factory=list)
    conflicts_and_versions: list[dict[str, Any]] = Field(default_factory=list)
    entity_resolutions: list[dict[str, Any]] = Field(default_factory=list)
    undetermined_or_gaps: list[str] = Field(default_factory=list)
    topology_edges_used: list[TopologyEdge] = Field(default_factory=list)
    latency_ms: float = 0.0
