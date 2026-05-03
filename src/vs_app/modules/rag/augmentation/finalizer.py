"""Bucketed value-stream finalizer.

The active flow is:
    1. Split llm_candidates into current-card + historical-pattern candidates.
    2. Run the current-card primary/related selection pass.
    3. Run the historical-pattern adjudication pass.
    4. Sanitize bucketed outputs back to candidates.
    5. Merge / dedupe across buckets via the bucket-priority sanitizer.
    6. selected_value_streams = primary_value_streams.

Rescue is OFF by default. When enabled it can only add to
``historical_implied_value_streams`` or ``needs_review_value_streams``;
it never adds to ``primary_value_streams``.

Old threshold-driven rescue/finalize code lives in ``legacy_finalizer.py``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import re
from typing import List

from .prompt_context import (
    build_historical_pattern_prompt,
    build_historical_pattern_system_prompt,
    build_primary_related_prompt,
    build_primary_related_system_prompt,
)

logger = logging.getLogger(__name__)


def generate_value_streams(
    query_for_prompt: str,
    llm_candidates: List[dict],
    auto_selected: List[dict] | None = None,
    historical_ticket_hits: List[dict] | None = None,
    enable_rescue: bool = False,
    official_jira_labels: List[str] | None = None,
) -> dict:
    from vs_app.integrations.clients.generation_service import GenerationService
    from vs_app.modules.prompts.loader import BucketedValueStreamSelectionResult

    if not llm_candidates:
        return _empty_response()

    current_card_candidates, historical_pattern_candidates = _split_bucketed_candidates(
        llm_candidates
    )

    current_card_parsed, historical_parsed = _run_bucketed_selection_passes(
        generation_service_cls=GenerationService,
        output_schema=BucketedValueStreamSelectionResult,
        query_for_prompt=query_for_prompt,
        current_card_candidates=current_card_candidates,
        historical_pattern_candidates=historical_pattern_candidates,
        historical_ticket_hits=list(historical_ticket_hits or []),
        official_jira_labels=list(official_jira_labels or []),
    )

    bucketed = _merge_bucketed_results(
        current_card_parsed,
        historical_parsed,
        llm_candidates,
        official_jira_labels=list(official_jira_labels or []),
    )

    rescued_historical: List[dict] = []
    rescued_review: List[dict] = []
    if enable_rescue:
        rescued_historical, rescued_review = _rescue_to_review_buckets(
            llm_candidates=llm_candidates,
            existing=bucketed,
            official_jira_labels=list(official_jira_labels or []),
        )

    primary = list(bucketed.get("primary_value_streams") or [])
    related = list(bucketed.get("related_value_streams") or [])
    historical_implied = list(bucketed.get("historical_implied_value_streams") or [])
    needs_review = list(bucketed.get("needs_review_value_streams") or [])
    rejected_historical = list(bucketed.get("rejected_historical_patterns") or [])
    selected = primary

    raw_response = {
        "primary_value_streams": primary,
        "related_value_streams": related,
        "historical_implied_value_streams": historical_implied,
        "needs_review_value_streams": needs_review,
        "rejected_historical_patterns": rejected_historical,
        "selected_value_streams": selected,
        "current_card_pass": current_card_parsed,
        "historical_pattern_pass": historical_parsed,
        "rescued_historical_implied": rescued_historical,
        "rescued_needs_review": rescued_review,
    }

    return {
        "primary_value_streams": primary,
        "related_value_streams": related,
        "historical_implied_value_streams": historical_implied,
        "needs_review_value_streams": needs_review,
        "rejected_historical_patterns": rejected_historical,
        "selected_value_streams": selected,
        "llm_selected_value_streams": _bucketed_selected_rows(bucketed),
        "rescued_confirmed_merged_value_streams": rescued_review,
        "rescued_historical_gap_fill_value_streams": rescued_historical,
        "dropped_historical_gap_fill_value_streams": [],
        "raw_response": raw_response,
        "candidates_used": llm_candidates,
    }


def deterministic_bucket_fallback(
    candidates: List[dict],
    *,
    official_jira_labels: List[str] | None = None,
) -> dict:
    from ..ranking.reranker import candidate_to_output

    primary: List[dict] = []
    related: List[dict] = []
    historical_implied: List[dict] = []
    needs_review: List[dict] = []

    for row in candidates:
        hint = row.get("decision_bucket_hint")
        if hint == "primary_candidate" and len(primary) < 3:
            primary.append(
                candidate_to_output(row, decision_bucket="primary", official_labels=official_jira_labels)
            )
        elif hint == "related_candidate" and len(related) < 7:
            related.append(
                candidate_to_output(row, decision_bucket="related", official_labels=official_jira_labels)
            )
        elif hint == "historical_candidate" and len(historical_implied) < 7:
            historical_implied.append(
                candidate_to_output(
                    row,
                    decision_bucket="historical_implied",
                    official_labels=official_jira_labels,
                )
            )
        elif len(needs_review) < 5:
            needs_review.append(
                candidate_to_output(row, decision_bucket="needs_review", official_labels=official_jira_labels)
            )

    return {
        "primary_value_streams": primary,
        "related_value_streams": related,
        "historical_implied_value_streams": historical_implied,
        "needs_review_value_streams": needs_review,
        "rejected_historical_patterns": [],
        "selected_value_streams": primary,
        "llm_selected_value_streams": [],
        "rescued_confirmed_merged_value_streams": [],
        "rescued_historical_gap_fill_value_streams": [],
        "dropped_historical_gap_fill_value_streams": [],
        "raw_response": None,
        "candidates_used": candidates,
    }


def _split_bucketed_candidates(llm_candidates: List[dict]) -> tuple[List[dict], List[dict]]:
    current_card_candidates: List[dict] = []
    historical_pattern_candidates: List[dict] = []
    for row in llm_candidates:
        hint = row.get("decision_bucket_hint")
        is_historical_only = bool(row.get("from_historical")) and not bool(row.get("from_semantic"))
        if hint == "historical_candidate" or is_historical_only:
            historical_pattern_candidates.append(row)
        else:
            current_card_candidates.append(row)
    return current_card_candidates, historical_pattern_candidates


def _run_bucketed_selection_passes(
    *,
    generation_service_cls,
    output_schema,
    query_for_prompt: str,
    current_card_candidates: List[dict],
    historical_pattern_candidates: List[dict],
    historical_ticket_hits: List[dict],
    official_jira_labels: List[str],
) -> tuple[dict, dict]:
    def run_current_card() -> dict:
        if not current_card_candidates:
            return _empty_bucketed()
        return _run_bucketed_selection_pass(
            gen_svc=generation_service_cls(),
            output_schema=output_schema,
            query_for_prompt=query_for_prompt,
            candidates=current_card_candidates,
            prompt_kind="current_card",
            official_jira_labels=official_jira_labels,
        )

    def run_historical_pattern() -> dict:
        if not historical_pattern_candidates:
            return _empty_bucketed()
        return _run_bucketed_selection_pass(
            gen_svc=generation_service_cls(),
            output_schema=output_schema,
            query_for_prompt=query_for_prompt,
            candidates=historical_pattern_candidates,
            historical_ticket_hits=historical_ticket_hits,
            prompt_kind="historical_pattern",
            official_jira_labels=official_jira_labels,
        )

    if current_card_candidates and historical_pattern_candidates:
        with ThreadPoolExecutor(max_workers=2) as executor:
            current_future = executor.submit(run_current_card)
            historical_future = executor.submit(run_historical_pattern)
            return current_future.result(), historical_future.result()

    return run_current_card(), run_historical_pattern()


def _run_bucketed_selection_pass(
    *,
    gen_svc,
    output_schema,
    query_for_prompt: str,
    candidates: List[dict],
    prompt_kind: str,
    official_jira_labels: List[str],
    historical_ticket_hits: List[dict] | None = None,
) -> dict:
    from ..ranking.reranker import sanitize_bucketed_selection

    if prompt_kind == "historical_pattern":
        prompt = build_historical_pattern_prompt(
            query_for_prompt=query_for_prompt,
            candidates=candidates,
            historical_ticket_hits=historical_ticket_hits or [],
        )
        system_prompt = build_historical_pattern_system_prompt()
    else:
        prompt = build_primary_related_prompt(
            query_for_prompt=query_for_prompt,
            candidates=candidates,
        )
        system_prompt = build_primary_related_system_prompt()

    result = gen_svc.generate_structured(
        query=prompt,
        output_schema=output_schema,
        system_prompt=system_prompt,
    )
    parsed = result.model_dump() if hasattr(result, "model_dump") else _empty_bucketed()
    return sanitize_bucketed_selection(parsed, candidates, official_labels=official_jira_labels)


def _merge_bucketed_results(
    current_card_result: dict,
    historical_result: dict,
    candidates: List[dict],
    *,
    official_jira_labels: List[str],
) -> dict:
    from ..ranking.reranker import sanitize_bucketed_selection

    merged = {
        "primary_value_streams": list(current_card_result.get("primary_value_streams") or []),
        "related_value_streams": list(current_card_result.get("related_value_streams") or []),
        "historical_implied_value_streams": list(
            historical_result.get("historical_implied_value_streams") or []
        ),
        "needs_review_value_streams": (
            list(current_card_result.get("needs_review_value_streams") or [])
            + list(historical_result.get("needs_review_value_streams") or [])
        ),
        "rejected_historical_patterns": list(
            historical_result.get("rejected_historical_patterns") or []
        ),
        "rejected_candidates": (
            list(current_card_result.get("rejected_candidates") or [])
            + list(historical_result.get("rejected_candidates") or [])
        ),
    }
    return sanitize_bucketed_selection(merged, candidates, official_labels=official_jira_labels)


def _rescue_to_review_buckets(
    *,
    llm_candidates: List[dict],
    existing: dict,
    official_jira_labels: List[str],
) -> tuple[List[dict], List[dict]]:
    """Rescue candidates only into historical_implied or needs_review.

    Never rescues into primary. Designed to surface evidence the LLM dropped
    so analysts can review it, without backdooring the primary list.
    """
    from ..ranking.reranker import candidate_to_output

    existing_keys = {
        _norm_key(str(row.get("entity_name") or ""))
        for row in _bucketed_selected_rows(existing)
    }
    rescued_historical: List[dict] = []
    rescued_review: List[dict] = []
    for row in llm_candidates:
        key = _norm_key(str(row.get("entity_name") or ""))
        if not key or key in existing_keys:
            continue
        hint = str(row.get("decision_bucket_hint") or "")
        if hint == "historical_candidate":
            selected = candidate_to_output(
                row,
                decision_bucket="historical_implied",
                reason=_business_reason_for_candidate(
                    row,
                    fallback="Similar prior tickets suggest this as a possible implied value stream.",
                ),
                official_labels=official_jira_labels,
            )
            existing.setdefault("historical_implied_value_streams", []).append(selected)
            rescued_historical.append(selected)
            existing_keys.add(key)
        elif hint == "needs_review":
            selected = candidate_to_output(
                row,
                decision_bucket="needs_review",
                reason=_business_reason_for_candidate(
                    row,
                    fallback="Evidence is weak; flagged for analyst review.",
                ),
                official_labels=official_jira_labels,
            )
            existing.setdefault("needs_review_value_streams", []).append(selected)
            rescued_review.append(selected)
            existing_keys.add(key)
    return rescued_historical, rescued_review


def _bucketed_selected_rows(bucketed: dict) -> List[dict]:
    return (
        list(bucketed.get("primary_value_streams") or [])
        + list(bucketed.get("related_value_streams") or [])
        + list(bucketed.get("historical_implied_value_streams") or [])
        + list(bucketed.get("needs_review_value_streams") or [])
    )


def _empty_bucketed() -> dict:
    return {
        "primary_value_streams": [],
        "related_value_streams": [],
        "historical_implied_value_streams": [],
        "needs_review_value_streams": [],
        "rejected_candidates": [],
        "rejected_historical_patterns": [],
    }


def _empty_response() -> dict:
    return {
        "primary_value_streams": [],
        "related_value_streams": [],
        "historical_implied_value_streams": [],
        "needs_review_value_streams": [],
        "rejected_historical_patterns": [],
        "selected_value_streams": [],
        "llm_selected_value_streams": [],
        "rescued_confirmed_merged_value_streams": [],
        "rescued_historical_gap_fill_value_streams": [],
        "dropped_historical_gap_fill_value_streams": [],
        "raw_response": None,
        "candidates_used": [],
    }


def _business_reason_for_candidate(row: dict, *, fallback: str) -> str:
    name = str(row.get("entity_name") or "").strip()
    description = _sentence_fragment(str(row.get("description") or "").strip())
    analog = _first_analog_summary(row)

    if description and analog:
        return (
            f"Selected because the idea card aligns to {description}. "
            f"Similar prior work shows the same pattern: {analog}"
        )
    if description:
        return f"Selected because the idea card aligns to {description}."
    if analog:
        return (
            f"Selected because similar prior work shows {name or 'this value stream'} "
            f"recurring in the same business pattern: {analog}"
        )
    return fallback


def _first_analog_summary(row: dict) -> str:
    for reason in row.get("historical_reasons") or []:
        clean = _clean_analog_reason(str(reason))
        if clean:
            return clean[:260]
    return ""


def _clean_analog_reason(reason: str) -> str:
    clean = " ".join((reason or "").split())
    clean = re.sub(r"^\[[^\]]+\]\s*", "", clean)
    return clean.strip()


def _sentence_fragment(text: str) -> str:
    fragment = " ".join((text or "").split()).strip()
    if not fragment:
        return ""
    fragment = fragment[:220].rstrip(" ,;:.")
    return fragment[:1].lower() + fragment[1:]


def _norm_key(value: str) -> str:
    return " ".join((value or "").strip().lower().split())


__all__ = [
    "generate_value_streams",
    "deterministic_bucket_fallback",
    "_split_bucketed_candidates",
]
