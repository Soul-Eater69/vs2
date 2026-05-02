from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ValueStreamRagResponse(BaseModel):
    primary_value_streams: list[dict] = Field(default_factory=list)
    related_value_streams: list[dict] = Field(default_factory=list)
    historical_implied_value_streams: list[dict] = Field(default_factory=list)
    needs_review_value_streams: list[dict] = Field(default_factory=list)
    rejected_historical_patterns: list[dict] = Field(default_factory=list)
    official_jira_labels: list[str] = Field(default_factory=list)
    supervision_quality: dict[str, Any] = Field(default_factory=dict)
    selected_value_streams: list[dict] = Field(default_factory=list)
    auto_selected_value_streams: list[dict] = Field(default_factory=list)
    llm_selected_value_streams: list[dict] = Field(default_factory=list)
    rescued_confirmed_merged_value_streams: list[dict] = Field(default_factory=list)
    rescued_historical_gap_fill_value_streams: list[dict] = Field(default_factory=list)
    dropped_historical_gap_fill_value_streams: list[dict] = Field(default_factory=list)
    rejected_candidates: list[dict] = Field(default_factory=list)
    semantic_candidate_value_streams: list[dict] = Field(default_factory=list)
    historical_candidate_value_streams: list[dict] = Field(default_factory=list)
    merged_candidate_value_streams: list[dict] = Field(default_factory=list)
    historical_ticket_hits: list[dict] = Field(default_factory=list)
    historical_value_stream_support: list[dict] = Field(default_factory=list)
    candidate_value_streams: list[dict] = Field(default_factory=list)
    llm_candidates: list[dict] = Field(default_factory=list)
    historical_source: str = ""
    raw_response: Any = None
    direct_llm_output: Any = None
    historical_llm_output: Any = None
    query_preparation: dict[str, Any] = Field(default_factory=dict)
    warnings: list[Any] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)
    historical_excluded_ticket_ids: list[str] = Field(default_factory=list)
    ground_truth: list[str] = Field(default_factory=list)

    @classmethod
    def from_result(cls, result: object) -> "ValueStreamRagResponse":
        primary = list(getattr(result, "primary_value_streams", []) or [])
        selected = primary or list(getattr(result, "selected_value_streams", []) or [])
        official_labels = list(getattr(result, "official_jira_labels", []) or [])
        return cls(
            primary_value_streams=primary,
            related_value_streams=list(getattr(result, "related_value_streams", []) or []),
            historical_implied_value_streams=list(
                getattr(result, "historical_implied_value_streams", []) or []
            ),
            needs_review_value_streams=list(getattr(result, "needs_review_value_streams", []) or []),
            rejected_historical_patterns=list(
                getattr(result, "rejected_historical_patterns", []) or []
            ),
            official_jira_labels=official_labels,
            supervision_quality=dict(getattr(result, "supervision_quality", {}) or {}),
            selected_value_streams=selected or primary,
            auto_selected_value_streams=list(getattr(result, "auto_selected_value_streams", []) or []),
            llm_selected_value_streams=list(getattr(result, "llm_selected_value_streams", []) or []),
            rescued_confirmed_merged_value_streams=list(
                getattr(result, "rescued_confirmed_merged_value_streams", []) or []
            ),
            rescued_historical_gap_fill_value_streams=list(
                getattr(result, "rescued_historical_gap_fill_value_streams", []) or []
            ),
            dropped_historical_gap_fill_value_streams=list(
                getattr(result, "dropped_historical_gap_fill_value_streams", []) or []
            ),
            rejected_candidates=list(getattr(result, "rejected_candidates", []) or []),
            semantic_candidate_value_streams=list(
                getattr(result, "semantic_candidate_value_streams", []) or []
            ),
            historical_candidate_value_streams=list(
                getattr(result, "historical_candidate_value_streams", []) or []
            ),
            merged_candidate_value_streams=list(
                getattr(result, "merged_candidate_value_streams", []) or []
            ),
            historical_ticket_hits=list(getattr(result, "historical_ticket_hits", []) or []),
            historical_value_stream_support=list(
                getattr(result, "historical_value_stream_support", []) or []
            ),
            candidate_value_streams=list(getattr(result, "candidate_value_streams", []) or []),
            llm_candidates=list(getattr(result, "llm_candidates", []) or []),
            historical_source=str(getattr(result, "historical_source", "") or ""),
            raw_response=getattr(result, "raw_response", None),
            direct_llm_output=getattr(result, "direct_llm_output", None),
            historical_llm_output=getattr(result, "historical_llm_output", None),
            query_preparation=dict(getattr(result, "query_preparation", {}) or {}),
            warnings=list(getattr(result, "warnings", []) or []),
            evidence=list(getattr(result, "evidence", []) or []),
            debug=dict(getattr(result, "debug", {}) or {}),
            historical_excluded_ticket_ids=list(
                getattr(result, "historical_excluded_ticket_ids", []) or []
            ),
            ground_truth=official_labels,
        )
