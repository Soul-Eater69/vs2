from __future__ import annotations

from vs_app.modules.rag.augmentation.finalizer import (
    _split_bucketed_candidates,
    deterministic_bucket_fallback,
)
from vs_app.modules.rag.ranking.reranker import sanitize_bucketed_selection


def _candidate(name: str, hint: str, *, semantic: bool = False, historical: bool = False) -> dict:
    return {
        "entity_id": name.lower().replace(" ", "-"),
        "entity_name": name,
        "decision_bucket_hint": hint,
        "evidence_tier": "historical_pattern_candidate" if historical else "strong_semantic",
        "candidate_lane": "historical_recall" if historical else "semantic_direct",
        "from_semantic": semantic,
        "from_historical": historical,
        "semantic_score": 1.4 if semantic else 0.0,
        "support_count": 3 if historical else 0,
        "direct_count": 2 if historical else 0,
        "implied_count": 1 if historical else 0,
    }


def test_deterministic_fallback_sets_selected_to_primary() -> None:
    candidates = [
        _candidate("Establish Product Offering", "primary_candidate", semantic=True),
        _candidate("Discover Business Insights", "related_candidate", semantic=True),
        _candidate("Manage Invoice and Payment", "historical_candidate", historical=True),
        _candidate("Issue Payment", "needs_review", historical=True),
    ]

    result = deterministic_bucket_fallback(candidates)

    assert result["selected_value_streams"] == result["primary_value_streams"]
    assert result["historical_implied_value_streams"][0]["entity_name"] == "Manage Invoice and Payment"
    assert result["needs_review_value_streams"][0]["decision_bucket"] == "needs_review"


def test_historical_candidates_are_split_out_of_current_card_pass() -> None:
    current, historical = _split_bucketed_candidates(
        [
            _candidate("Current", "primary_candidate", semantic=True),
            _candidate("Historical", "historical_candidate", historical=True),
        ]
    )

    assert [row["entity_name"] for row in current] == ["Current"]
    assert [row["entity_name"] for row in historical] == ["Historical"]


def test_bucket_sanitizer_dedupes_to_highest_priority_bucket() -> None:
    candidates = [_candidate("Manage Member Care", "primary_candidate", semantic=True)]
    parsed = {
        "needs_review_value_streams": [{"entity_name": "Manage Member Care", "reason": "weak"}],
        "primary_value_streams": [{"entity_name": "Manage Member Care", "reason": "strong"}],
    }

    result = sanitize_bucketed_selection(parsed, candidates)

    assert [row["entity_name"] for row in result["primary_value_streams"]] == ["Manage Member Care"]
    assert result["needs_review_value_streams"] == []


def test_deterministic_fallback_keeps_historical_only_out_of_primary() -> None:
    candidates = [
        _candidate("Manage Invoice and Payment", "historical_candidate", historical=True),
    ]

    result = deterministic_bucket_fallback(candidates)

    assert result["primary_value_streams"] == []
    assert result["selected_value_streams"] == result["primary_value_streams"]
    assert result["historical_implied_value_streams"][0]["entity_name"] == "Manage Invoice and Payment"


def test_deterministic_fallback_preserves_rejected_historical_patterns_field() -> None:
    candidates = [_candidate("Establish Product Offering", "primary_candidate", semantic=True)]

    result = deterministic_bucket_fallback(candidates)

    assert "rejected_historical_patterns" in result
    assert result["rejected_historical_patterns"] == []


def test_generate_value_streams_rescue_is_off_by_default() -> None:
    import inspect

    from vs_app.modules.rag.augmentation.finalizer import generate_value_streams

    signature = inspect.signature(generate_value_streams)
    assert signature.parameters["enable_rescue"].default is False
