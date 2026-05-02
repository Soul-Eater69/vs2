from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
from typing import Any, Dict, List, Optional


def select_value_streams(
    query: str,
    *,
    fetch_count: int = 12,
    top_k_value_streams: int | None = None,
    top_k_historical: int | None = None,
    historical_faiss_dir: str = "ticket_data/_faiss",
    allowed_value_stream_names: Optional[List[str]] = None,
    exclude_ticket_ids: Optional[List[str]] = None,
    use_llm_finalizer: bool = True,
    enable_auto_select: bool = False,
    enable_rescue: bool = False,
    official_jira_labels: Optional[List[str]] = None,
) -> dict:
    from .augmentation.candidate_merger import merge_candidate_sources
    from .augmentation.finalizer import deterministic_bucket_fallback, generate_value_streams
    from .fingerprints import build_rag_debug_fingerprints
    from .query.views import clean_ppt_text, condense_idea_card
    from .retrieval.historical_retriever import filter_historical_result, retrieve_historical_support
    from .retrieval.semantic_retriever import retrieve_semantic_candidates
    from .service import build_supervision_quality

    semantic_top_k = min(max(5, top_k_value_streams or fetch_count), 50)
    historical_top_k = min(max(5, top_k_historical or fetch_count), 40)
    max_llm_candidates = 50
    cleaned_query = clean_ppt_text(query)

    with ThreadPoolExecutor(max_workers=2) as executor:
        condense_future = executor.submit(condense_idea_card, query, max_chars=3500)
        semantic_future = executor.submit(
            retrieve_semantic_candidates,
            cleaned_query,
            top_k=semantic_top_k,
            allowed_value_stream_names=allowed_value_stream_names,
        )
        query_for_prompt = condense_future.result()
        semantic_candidates = semantic_future.result()

    historical = _retrieve_historical_support_compat(
        retrieve_historical_support,
        query_for_prompt or cleaned_query,
        historical_faiss_dir=historical_faiss_dir,
        max_ticket_hits=historical_top_k,
        exclude_ticket_ids=exclude_ticket_ids,
    )
    historical = filter_historical_result(historical, exclude_ticket_ids)

    augmented = merge_candidate_sources(
        semantic_candidates,
        historical.get("historical_value_stream_support", []),
        max_llm_candidates=max_llm_candidates,
        enable_auto_select=enable_auto_select,
    )
    if use_llm_finalizer:
        generated = generate_value_streams(
            query_for_prompt=query_for_prompt or cleaned_query,
            llm_candidates=augmented["llm_candidates"],
            auto_selected=augmented["auto_selected_value_streams"],
            historical_ticket_hits=historical.get("historical_ticket_hits", []),
            enable_rescue=enable_rescue,
            official_jira_labels=official_jira_labels,
        )
    else:
        generated = deterministic_bucket_fallback(
            augmented["llm_candidates"],
            official_jira_labels=official_jira_labels,
        )
    raw_response = generated["raw_response"]
    primary = list(generated.get("primary_value_streams", []) or [])
    debug = build_rag_debug_fingerprints(
        cleaned_query=cleaned_query,
        query_for_prompt=query_for_prompt,
        semantic_candidates=semantic_candidates,
        historical_support=historical.get("historical_value_stream_support", []),
        merged_candidates=augmented["merged_candidates"],
        llm_candidates=generated["candidates_used"],
        llm_selected=generated["llm_selected_value_streams"],
        final_selected=primary,
    )
    return {
        "primary_value_streams": primary,
        "related_value_streams": list(generated.get("related_value_streams", []) or []),
        "historical_implied_value_streams": list(
            generated.get("historical_implied_value_streams", []) or []
        ),
        "needs_review_value_streams": list(generated.get("needs_review_value_streams", []) or []),
        "rejected_historical_patterns": list(
            generated.get("rejected_historical_patterns", []) or []
        ),
        "official_jira_labels": list(official_jira_labels or []),
        "supervision_quality": build_supervision_quality(list(official_jira_labels or [])),
        "selected_value_streams": primary,
        "auto_selected_value_streams": augmented["auto_selected_value_streams"],
        "llm_selected_value_streams": generated["llm_selected_value_streams"],
        "rescued_confirmed_merged_value_streams": generated.get(
            "rescued_confirmed_merged_value_streams",
            [],
        ),
        "rescued_historical_gap_fill_value_streams": generated.get(
            "rescued_historical_gap_fill_value_streams",
            [],
        ),
        "dropped_historical_gap_fill_value_streams": generated.get(
            "dropped_historical_gap_fill_value_streams",
            [],
        ),
        "rejected_candidates": [],
        "semantic_candidate_value_streams": semantic_candidates,
        "historical_candidate_value_streams": historical.get("historical_value_stream_support", []),
        "merged_candidate_value_streams": augmented["merged_candidates"],
        "historical_ticket_hits": historical.get("historical_ticket_hits", []),
        "historical_value_stream_support": historical.get("historical_value_stream_support", []),
        "candidate_value_streams": augmented["merged_candidates"],
        "llm_candidates": generated["candidates_used"],
        "historical_source": historical.get("historical_source", ""),
        "raw_response": raw_response,
        "direct_llm_output": (
            raw_response.get("current_card_pass") if isinstance(raw_response, dict) else None
        ),
        "historical_llm_output": (
            raw_response.get("historical_pattern_pass") if isinstance(raw_response, dict) else None
        ),
        "query_preparation": {
            "cleaned_query": cleaned_query,
            "query_for_prompt": query_for_prompt,
        },
        "warnings": [],
        "debug": debug,
        "historical_excluded_ticket_ids": list(exclude_ticket_ids or []),
        "ground_truth": list(official_jira_labels or []),
    }


def _retrieve_historical_support_compat(
    retrieve_historical_support,
    query: str,
    *,
    historical_faiss_dir: str,
    max_ticket_hits: int,
    exclude_ticket_ids: Optional[List[str]] = None,
) -> dict:
    kwargs = {
        "historical_faiss_dir": historical_faiss_dir,
        "max_ticket_hits": max_ticket_hits,
    }
    if "exclude_ticket_ids" in inspect.signature(retrieve_historical_support).parameters:
        kwargs["exclude_ticket_ids"] = exclude_ticket_ids
    return retrieve_historical_support(query, **kwargs)


def run_historical_rag_pipeline(
    ppt_text: str,
    *,
    allowed_value_stream_names: Optional[List[str]] = None,
    fetch_count: int = 12,
    historical_faiss_dir: str = "ticket_data/_faiss",
) -> Dict[str, Any]:
    result = select_value_streams(
        ppt_text,
        fetch_count=fetch_count,
        historical_faiss_dir=historical_faiss_dir,
        allowed_value_stream_names=allowed_value_stream_names,
    )
    return {
        "primary_value_streams": result.get("primary_value_streams", []),
        "related_value_streams": result.get("related_value_streams", []),
        "historical_implied_value_streams": result.get("historical_implied_value_streams", []),
        "needs_review_value_streams": result.get("needs_review_value_streams", []),
        "rejected_historical_patterns": result.get("rejected_historical_patterns", []),
        "official_jira_labels": result.get("official_jira_labels", []),
        "supervision_quality": result.get("supervision_quality", {}),
        "selected_value_streams": result.get("selected_value_streams", []),
        "auto_selected_value_streams": result.get("auto_selected_value_streams", []),
        "llm_selected_value_streams": result.get("llm_selected_value_streams", []),
        "rescued_confirmed_merged_value_streams": result.get(
            "rescued_confirmed_merged_value_streams",
            [],
        ),
        "rescued_historical_gap_fill_value_streams": result.get(
            "rescued_historical_gap_fill_value_streams",
            [],
        ),
        "dropped_historical_gap_fill_value_streams": result.get(
            "dropped_historical_gap_fill_value_streams",
            [],
        ),
        "rejected_candidates": result.get("rejected_candidates", []),
        "semantic_candidate_value_streams": result.get("semantic_candidate_value_streams", []),
        "historical_candidate_value_streams": result.get("historical_candidate_value_streams", []),
        "merged_candidate_value_streams": result.get("merged_candidate_value_streams", []),
        "historical_ticket_hits": result.get("historical_ticket_hits", []),
        "historical_value_stream_support": result.get("historical_value_stream_support", []),
        "candidate_value_streams": result.get("candidate_value_streams", []),
        "llm_candidates": result.get("llm_candidates", []),
        "historical_source": result.get("historical_source", ""),
        "raw_response": result.get("raw_response"),
        "query_preparation": result.get("query_preparation", {}),
        "warnings": result.get("warnings", []),
        "debug": result.get("debug", {}),
        "historical_excluded_ticket_ids": result.get("historical_excluded_ticket_ids", []),
    }
