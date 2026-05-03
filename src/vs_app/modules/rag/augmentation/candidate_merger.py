"""Merge semantic + historical candidates and tier them by evidence.

The merger only decides which candidates are worth showing to the LLM and what
evidence bucket they belong to. It does not decide final truth — that happens
later in the bucketed finalizer + LLM passes.

Old debug fields (``ranking_score``, ``historical_strength``, ``candidate_lane``,
``candidate_status``, ``candidate_status_reason``) are still populated so the
debug/UI surface keeps working, but they no longer drive selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateMergePolicy:
    """Candidate-window controls. Not business truth thresholds."""

    max_primary_candidates: int = 15
    max_related_candidates: int = 15
    max_historical_pattern_candidates: int = 20
    max_review_candidates: int = 8
    strong_semantic_rank: int = 5
    related_semantic_rank: int = 15
    min_multi_ticket_support: int = 2


DEFAULT_POLICY = CandidateMergePolicy()


_TIER_PRIORITY = {
    "strong_cross_evidence": 90,
    "cross_evidence": 80,
    "strong_semantic": 70,
    "related_semantic": 60,
    "historical_pattern_candidate": 50,
    "weak_historical_pattern": 30,
    "weak_historical": 20,
    "weak": 0,
}


def merge_candidate_sources(
    semantic_candidates: List[dict],
    historical_support: List[dict],
    *,
    max_llm_candidates: int = 50,
    enable_auto_select: bool = False,
    policy: CandidateMergePolicy | None = None,
    **_legacy_thresholds,
) -> dict:
    active_policy = policy or DEFAULT_POLICY
    by_name: Dict[str, dict] = {}

    semantic_rows = sorted(
        [dict(row) for row in semantic_candidates],
        key=lambda row: float(row.get("semantic_score", 0.0) or 0.0),
        reverse=True,
    )
    for idx, row in enumerate(semantic_rows, start=1):
        row["semantic_rank"] = idx

    for row in semantic_rows:
        name = str(row.get("entity_name") or "").strip()
        if not name:
            continue
        by_name[_norm_name(name)] = _empty_row_from_semantic(row)

    for row in historical_support:
        name = str(row.get("entity_name") or "").strip()
        if not name:
            continue
        key = _norm_name(name)
        existing = by_name.get(key) or _empty_row_from_historical(row)
        _apply_historical_signal(existing, row)
        by_name[key] = existing

    merged = list(by_name.values())
    for row in merged:
        evidence_tier, bucket_hint, evidence_summary = assign_evidence_tier(
            row,
            policy=active_policy,
        )
        row["evidence_tier"] = evidence_tier
        row["decision_bucket_hint"] = bucket_hint
        row["evidence_summary"] = evidence_summary
        row["tier_priority"] = _TIER_PRIORITY.get(evidence_tier, 0)
        row["bucket"] = _legacy_bucket_label(row)
        row["candidate_lane"] = _legacy_candidate_lane(row)
        row["historical_strength"] = debug_historical_strength(row)
        row["ranking_score"] = debug_ranking_score(row)

    auto_selected: List[dict] = []
    if enable_auto_select:
        for row in merged:
            if row["evidence_tier"] == "strong_cross_evidence":
                row["candidate_status"] = "auto_selected"
                row["candidate_status_reason"] = "strong_cross_evidence"
                auto_selected.append(_to_selected(row))

    llm_candidates = _select_bucketed_llm_candidates(
        [row for row in merged if row.get("candidate_status") != "auto_selected"],
        max_llm_candidates=max_llm_candidates,
        policy=active_policy,
    )

    if _legacy_thresholds:
        logger.debug("[MERGE] ignoring legacy threshold kwargs: %s", sorted(_legacy_thresholds))

    logger.info(
        "[HIST-RAG] %d merged candidates -> %d auto-selected, %d for LLM (cap=%d)",
        len(merged),
        len(auto_selected),
        len(llm_candidates),
        max_llm_candidates,
    )

    return {
        "merged_candidates": merged,
        "auto_selected_value_streams": auto_selected,
        "llm_candidates": llm_candidates,
    }


def assign_evidence_tier(
    row: dict,
    *,
    policy: CandidateMergePolicy | None = None,
) -> Tuple[str, str, str]:
    active = policy or DEFAULT_POLICY
    from_semantic = bool(row.get("from_semantic"))
    from_historical = bool(row.get("from_historical"))
    semantic_rank = row.get("semantic_rank")

    direct_count = int(row.get("direct_count", 0) or 0)
    implied_count = int(row.get("implied_count", 0) or 0)
    official_unclassified_count = int(row.get("official_unclassified_count", 0) or 0)
    ticket_count = _ticket_count(row)
    has_labeled_history = bool(direct_count or implied_count or official_unclassified_count)
    has_multi_ticket_history = ticket_count >= active.min_multi_ticket_support

    if from_semantic and from_historical:
        if has_labeled_history or has_multi_ticket_history:
            return (
                "strong_cross_evidence",
                "primary_candidate",
                "Current-card semantic evidence and historical precedent both support this value stream.",
            )
        return (
            "cross_evidence",
            "primary_candidate",
            "Current-card semantic evidence and historical retrieval both surfaced this value stream.",
        )

    if from_semantic:
        if isinstance(semantic_rank, int) and semantic_rank <= active.strong_semantic_rank:
            return (
                "strong_semantic",
                "primary_candidate",
                "This value stream is one of the strongest current-card semantic matches.",
            )
        if isinstance(semantic_rank, int) and semantic_rank <= active.related_semantic_rank:
            return (
                "related_semantic",
                "related_candidate",
                "This value stream is semantically related to the current idea card but may not be primary.",
            )
        return (
            "weak",
            "needs_review",
            "This semantic candidate is outside the strongest current-card match set.",
        )

    if from_historical:
        if has_multi_ticket_history and has_labeled_history:
            return (
                "historical_pattern_candidate",
                "historical_candidate",
                "Multiple historical tickets suggest this as a possible implied value-stream pattern.",
            )
        if has_labeled_history:
            return (
                "weak_historical_pattern",
                "needs_review",
                "Historical support exists, but it is not repeated across enough tickets to trust automatically.",
            )
        return (
            "weak_historical",
            "needs_review",
            "Historical-only evidence is weak or lacks classified value-stream support.",
        )

    return ("weak", "needs_review", "No strong semantic or historical evidence.")


def debug_historical_strength(row: dict) -> float:
    """Categorical debug score. Not used to decide selection."""
    ticket_count = _ticket_count(row)
    labeled_count = (
        int(row.get("direct_count", 0) or 0)
        + int(row.get("implied_count", 0) or 0)
        + int(row.get("official_unclassified_count", 0) or 0)
    )
    return float(ticket_count * 10 + labeled_count)


def debug_ranking_score(row: dict) -> float:
    """Tier-priority + semantic-rank component. Debug only."""
    semantic_rank = row.get("semantic_rank")
    if isinstance(semantic_rank, int):
        semantic_component = max(0.0, 100.0 - float(semantic_rank))
    else:
        semantic_component = 0.0
    return (
        float(_TIER_PRIORITY.get(str(row.get("evidence_tier") or ""), 0))
        + semantic_component
        + debug_historical_strength(row)
    )


def current_card_sort_key(row: dict) -> tuple:
    semantic_rank = row.get("semantic_rank")
    rank_value = int(semantic_rank) if isinstance(semantic_rank, int) else 999
    return (
        int(row.get("tier_priority", 0) or 0),
        -rank_value,
        bool(row.get("from_historical")),
        _ticket_count(row),
    )


def historical_pattern_sort_key(row: dict) -> tuple:
    return (
        _ticket_count(row),
        int(row.get("direct_count", 0) or 0),
        int(row.get("implied_count", 0) or 0),
        int(row.get("official_unclassified_count", 0) or 0),
        int(row.get("tier_priority", 0) or 0),
    )


def review_sort_key(row: dict) -> tuple:
    return (
        int(row.get("tier_priority", 0) or 0),
        _ticket_count(row),
        int(row.get("direct_count", 0) or 0),
    )


def _select_bucketed_llm_candidates(
    merged: List[dict],
    *,
    max_llm_candidates: int,
    policy: CandidateMergePolicy,
) -> List[dict]:
    primary_pool: List[dict] = []
    related_pool: List[dict] = []
    historical_pool: List[dict] = []
    review_pool: List[dict] = []

    for row in merged:
        hint = row.get("decision_bucket_hint")
        if hint == "primary_candidate":
            primary_pool.append(row)
        elif hint == "related_candidate":
            related_pool.append(row)
        elif hint == "historical_candidate":
            historical_pool.append(row)
        else:
            review_pool.append(row)

    selected = (
        sorted(primary_pool, key=current_card_sort_key, reverse=True)[: policy.max_primary_candidates]
        + sorted(related_pool, key=current_card_sort_key, reverse=True)[: policy.max_related_candidates]
        + sorted(historical_pool, key=historical_pattern_sort_key, reverse=True)[: policy.max_historical_pattern_candidates]
        + sorted(review_pool, key=review_sort_key, reverse=True)[: policy.max_review_candidates]
    )
    selected = selected[: max(0, max_llm_candidates)]
    selected_keys = {_norm_name(str(row.get("entity_name") or "")) for row in selected}

    for row in merged:
        if _norm_name(str(row.get("entity_name") or "")) in selected_keys:
            row["candidate_status"] = "sent_to_llm"
            row["candidate_status_reason"] = str(row.get("decision_bucket_hint") or "needs_review")
        else:
            row["candidate_status"] = "dropped_before_llm"
            row["candidate_status_reason"] = "llm_candidate_cap"

    return selected


def _empty_row_from_semantic(row: dict) -> dict:
    return {
        "entity_id": str(row.get("entity_id") or "").strip(),
        "entity_name": str(row.get("entity_name") or "").strip(),
        "description": str(row.get("description") or "").strip(),
        "semantic_score": float(row.get("semantic_score", 0.0) or 0.0),
        "from_semantic": True,
        "from_historical": False,
        "semantic_rank": int(row.get("semantic_rank", 0) or 0),
        "support_count": 0,
        "direct_count": 0,
        "implied_count": 0,
        "official_unclassified_count": 0,
        "weighted_support_count": 0.0,
        "weighted_direct_count": 0.0,
        "weighted_implied_count": 0.0,
        "weighted_official_unclassified_count": 0.0,
        "best_support_score": 0.0,
        "avg_support_score": 0.0,
        "supporting_ticket_ids": [],
        "supporting_chunk_ids": [],
        "historical_reasons": [],
        "label_sources": [],
        "candidate_status": "unclassified",
        "candidate_status_reason": "",
    }


def _empty_row_from_historical(row: dict) -> dict:
    return {
        "entity_id": str(row.get("entity_id") or "").strip(),
        "entity_name": str(row.get("entity_name") or "").strip(),
        "description": "",
        "semantic_score": 0.0,
        "from_semantic": False,
        "from_historical": True,
        "semantic_rank": None,
        "support_count": 0,
        "direct_count": 0,
        "implied_count": 0,
        "official_unclassified_count": 0,
        "weighted_support_count": 0.0,
        "weighted_direct_count": 0.0,
        "weighted_implied_count": 0.0,
        "weighted_official_unclassified_count": 0.0,
        "best_support_score": 0.0,
        "avg_support_score": 0.0,
        "supporting_ticket_ids": [],
        "supporting_chunk_ids": [],
        "historical_reasons": [],
        "label_sources": [],
        "candidate_status": "unclassified",
        "candidate_status_reason": "",
    }


def _apply_historical_signal(existing: dict, row: dict) -> None:
    existing["from_historical"] = True
    existing["support_count"] = int(row.get("support_count", 0) or 0)
    existing["direct_count"] = int(row.get("direct_count", 0) or 0)
    existing["implied_count"] = int(row.get("implied_count", 0) or 0)
    existing["official_unclassified_count"] = int(row.get("official_unclassified_count", 0) or 0)
    existing["weighted_support_count"] = float(row.get("weighted_support_count", 0.0) or 0.0)
    existing["weighted_direct_count"] = float(row.get("weighted_direct_count", 0.0) or 0.0)
    existing["weighted_implied_count"] = float(row.get("weighted_implied_count", 0.0) or 0.0)
    existing["weighted_official_unclassified_count"] = float(
        row.get("weighted_official_unclassified_count", 0.0) or 0.0
    )
    existing["best_support_score"] = float(row.get("best_support_score", 0.0) or 0.0)
    existing["avg_support_score"] = float(row.get("avg_support_score", 0.0) or 0.0)
    existing["supporting_ticket_ids"] = list(row.get("supporting_ticket_ids") or [])
    existing["supporting_chunk_ids"] = list(row.get("supporting_chunk_ids") or [])
    existing["historical_reasons"] = list(row.get("historical_reasons") or [])[:3]
    existing["label_sources"] = list(row.get("label_sources") or [])
    if not existing.get("entity_id"):
        existing["entity_id"] = str(row.get("entity_id") or "").strip()


def _legacy_bucket_label(row: dict) -> str:
    if row.get("from_semantic") and row.get("from_historical"):
        return "semantic_plus_historical"
    if row.get("from_semantic"):
        return "semantic_only"
    return "historical_only"


def _legacy_candidate_lane(row: dict) -> str:
    """Debug-only lane label kept for the existing UI/debug payload."""
    if row.get("from_semantic") and row.get("from_historical"):
        return "confirmed_direct"
    if row.get("from_historical"):
        return "historical_recall"
    if row.get("from_semantic"):
        return "semantic_direct"
    return "weak_noise"


def _to_selected(row: dict) -> dict:
    return {
        "entity_id": str(row.get("entity_id") or "").strip(),
        "entity_name": str(row.get("entity_name") or "").strip(),
        "confidence": 0.85,
        "reason": _business_reason_for_candidate(
            row,
            fallback=(
                "Selected because the idea card directly aligns to this value stream and "
                "similar prior tickets show the same business pattern."
            ),
        ),
        "supporting_ticket_ids": list(row.get("supporting_ticket_ids") or [])[:5],
        "supporting_chunk_ids": list(row.get("supporting_chunk_ids") or [])[:5],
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


def _ticket_count(row: dict) -> int:
    return len(
        {
            str(tid).strip().lower()
            for tid in row.get("supporting_ticket_ids") or []
            if str(tid).strip()
        }
    )


def _norm_name(value: str) -> str:
    return " ".join((value or "").strip().lower().split())


__all__ = [
    "CandidateMergePolicy",
    "DEFAULT_POLICY",
    "merge_candidate_sources",
    "assign_evidence_tier",
    "debug_historical_strength",
    "debug_ranking_score",
    "current_card_sort_key",
    "historical_pattern_sort_key",
    "review_sort_key",
]
