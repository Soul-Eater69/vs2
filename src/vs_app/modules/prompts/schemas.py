from __future__ import annotations

from pydantic import BaseModel, Field


class SelectedValueStream(BaseModel):
    entity_id: str = ""
    entity_name: str = ""
    confidence: float = 0.0
    reason: str = ""


class RejectedCandidate(BaseModel):
    entity_id: str = ""
    entity_name: str = ""
    reason: str = ""


class SelectionResult(BaseModel):
    selected_value_streams: list[SelectedValueStream] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)


class VsClassificationItem(BaseModel):
    vs_name: str = ""
    inference_type: str = "direct"
    reason: str = ""


class VsClassificationResult(BaseModel):
    value_streams: list[VsClassificationItem] = Field(default_factory=list)


class SummaryOutput(BaseModel):
    summary_text: str = ""
    business_problem: str = ""
    business_capability: str = ""
    key_terms: list[str] = Field(default_factory=list)
    stakeholders: list[str] = Field(default_factory=list)
    systems_and_products: list[str] = Field(default_factory=list)


class VsVerifierMapping(BaseModel):
    raw_name: str = ""
    approved_value_stream: str = ""


class VsVerifierResult(BaseModel):
    mappings: list[VsVerifierMapping] = Field(default_factory=list)


class BucketedValueStreamSelectionResult(BaseModel):
    primary_value_streams: list[SelectedValueStream] = Field(default_factory=list)
    related_value_streams: list[SelectedValueStream] = Field(default_factory=list)
    historical_implied_value_streams: list[SelectedValueStream] = Field(default_factory=list)
    needs_review_value_streams: list[SelectedValueStream] = Field(default_factory=list)
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    rejected_historical_patterns: list[RejectedCandidate] = Field(default_factory=list)
