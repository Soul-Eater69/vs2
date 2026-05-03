from __future__ import annotations

from vs_app.modules.rag.augmentation.candidate_merger import merge_candidate_sources


def test_bucketed_merger_assigns_evidence_tiers_and_hints() -> None:
    result = merge_candidate_sources(
        [
            {
                "entity_id": "vs-1",
                "entity_name": "Manage Member Care",
                "description": "Member care workflow",
                "semantic_score": 1.4,
            },
            {
                "entity_id": "vs-2",
                "entity_name": "Discover Business Insights",
                "description": "Reporting workflow",
                "semantic_score": 0.8,
            },
        ],
        [
            {
                "entity_id": "vs-1",
                "entity_name": "Manage Member Care",
                "support_count": 2,
                "direct_count": 1,
                "implied_count": 1,
                "weighted_support_count": 1.0,
                "best_support_score": 0.7,
                "avg_support_score": 0.6,
            },
            {
                "entity_id": "vs-3",
                "entity_name": "Manage Invoice and Payment",
                "support_count": 3,
                "direct_count": 2,
                "implied_count": 1,
                "weighted_support_count": 1.2,
                "best_support_score": 0.68,
                "avg_support_score": 0.6,
                "supporting_ticket_ids": ["IDMT-1", "IDMT-2", "IDMT-3"],
            },
            {
                "entity_id": "vs-4",
                "entity_name": "Issue Payment",
                "support_count": 1,
                "direct_count": 0,
                "implied_count": 1,
                "weighted_support_count": 0.2,
                "best_support_score": 0.4,
                "avg_support_score": 0.4,
            },
        ],
        max_llm_candidates=10,
    )

    by_name = {row["entity_name"]: row for row in result["merged_candidates"]}

    assert by_name["Manage Member Care"]["evidence_tier"] == "strong_cross_evidence"
    assert by_name["Manage Member Care"]["decision_bucket_hint"] == "primary_candidate"
    assert by_name["Discover Business Insights"]["evidence_tier"] == "strong_semantic"
    assert by_name["Manage Invoice and Payment"]["evidence_tier"] == "historical_pattern_candidate"
    assert by_name["Manage Invoice and Payment"]["decision_bucket_hint"] == "historical_candidate"
    assert by_name["Issue Payment"]["decision_bucket_hint"] == "needs_review"
    assert by_name["Issue Payment"]["evidence_summary"]
    assert result["auto_selected_value_streams"] == []


def test_bucketed_merger_can_auto_select_only_when_enabled() -> None:
    semantic = [
        {
            "entity_id": "vs-1",
            "entity_name": "Appeal Decision",
            "description": "Appeal workflow",
            "semantic_score": 1.6,
        }
    ]
    historical = [
        {
            "entity_id": "vs-1",
            "entity_name": "Appeal Decision",
            "support_count": 4,
            "direct_count": 2,
            "implied_count": 2,
            "weighted_support_count": 1.6,
            "best_support_score": 0.72,
            "avg_support_score": 0.62,
        }
    ]

    default_result = merge_candidate_sources(semantic, historical)
    enabled_result = merge_candidate_sources(semantic, historical, enable_auto_select=True)

    assert default_result["auto_selected_value_streams"] == []
    assert enabled_result["auto_selected_value_streams"][0]["entity_name"] == "Appeal Decision"
