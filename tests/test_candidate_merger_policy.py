from __future__ import annotations

from vs_app.modules.rag.augmentation.candidate_merger import (
    CandidateMergePolicy,
    merge_candidate_sources,
)


def _semantic(name: str, score: float, idx: int = 0) -> dict:
    return {
        "entity_id": f"vs-{idx}",
        "entity_name": name,
        "description": f"{name} workflow",
        "semantic_score": score,
    }


def _historical(
    name: str,
    *,
    direct: int = 0,
    implied: int = 0,
    official_unclassified: int = 0,
    tickets: list[str] | None = None,
    best: float = 0.7,
    avg: float = 0.6,
) -> dict:
    ticket_ids = tickets or [f"IDMT-{i}" for i in range(1, max(direct + implied + official_unclassified, 1) + 1)]
    return {
        "entity_name": name,
        "support_count": direct + implied + official_unclassified,
        "direct_count": direct,
        "implied_count": implied,
        "official_unclassified_count": official_unclassified,
        "weighted_support_count": float(direct + implied + official_unclassified),
        "best_support_score": best,
        "avg_support_score": avg,
        "supporting_ticket_ids": ticket_ids,
        "historical_reasons": [f"[{ticket_ids[0]} / direct] sample analog"],
        "label_sources": ["jira_issuelinks"],
    }


def _row(result: dict, name: str) -> dict:
    return {row["entity_name"]: row for row in result["merged_candidates"]}[name]


def test_strong_semantic_rank_one_becomes_primary_candidate() -> None:
    result = merge_candidate_sources([_semantic("Resolve Request-Inquiry", 1.6, idx=1)], [])

    row = _row(result, "Resolve Request-Inquiry")
    assert row["evidence_tier"] == "strong_semantic"
    assert row["decision_bucket_hint"] == "primary_candidate"


def test_semantic_rank_outside_top_five_but_within_fifteen_is_related() -> None:
    semantics = [_semantic(f"VS {idx}", 1.5 - idx * 0.02, idx=idx) for idx in range(12)]
    result = merge_candidate_sources(semantics, [])

    rank_twelve = _row(result, "VS 11")
    assert rank_twelve["evidence_tier"] == "related_semantic"
    assert rank_twelve["decision_bucket_hint"] == "related_candidate"


def test_semantic_plus_historical_becomes_strong_cross_evidence() -> None:
    result = merge_candidate_sources(
        [_semantic("Manage Member Care", 1.4, idx=1)],
        [_historical("Manage Member Care", direct=1, implied=1, tickets=["IDMT-1", "IDMT-2"])],
    )

    row = _row(result, "Manage Member Care")
    assert row["evidence_tier"] == "strong_cross_evidence"
    assert row["decision_bucket_hint"] == "primary_candidate"


def test_multi_ticket_historical_only_becomes_historical_pattern_candidate() -> None:
    result = merge_candidate_sources(
        [],
        [
            _historical(
                "Manage Invoice and Payment",
                direct=2,
                implied=1,
                tickets=["IDMT-1", "IDMT-2", "IDMT-3"],
            )
        ],
    )

    row = _row(result, "Manage Invoice and Payment")
    assert row["evidence_tier"] == "historical_pattern_candidate"
    assert row["decision_bucket_hint"] == "historical_candidate"


def test_single_ticket_historical_only_lands_in_needs_review() -> None:
    result = merge_candidate_sources(
        [],
        [_historical("Issue Payment", implied=1, tickets=["IDMT-99"])],
    )

    row = _row(result, "Issue Payment")
    assert row["decision_bucket_hint"] == "needs_review"
    assert row["evidence_tier"] in {"weak_historical_pattern", "weak_historical"}


def test_auto_select_disabled_by_default() -> None:
    result = merge_candidate_sources(
        [_semantic("Adjudicate Claim", 1.6, idx=1)],
        [_historical("Adjudicate Claim", direct=2, tickets=["IDMT-1", "IDMT-2"])],
    )

    assert result["auto_selected_value_streams"] == []


def test_auto_select_only_fires_for_strong_cross_evidence() -> None:
    result = merge_candidate_sources(
        [_semantic("Adjudicate Claim", 1.6, idx=1)],
        [_historical("Adjudicate Claim", direct=2, tickets=["IDMT-1", "IDMT-2"])],
        enable_auto_select=True,
    )

    assert [row["entity_name"] for row in result["auto_selected_value_streams"]] == ["Adjudicate Claim"]


def test_auto_select_never_fires_for_historical_only() -> None:
    result = merge_candidate_sources(
        [],
        [_historical("Issue Payment", direct=4, tickets=["IDMT-1", "IDMT-2", "IDMT-3", "IDMT-4"])],
        enable_auto_select=True,
    )

    assert result["auto_selected_value_streams"] == []


def test_legacy_threshold_kwargs_are_swallowed_silently() -> None:
    result = merge_candidate_sources(
        [_semantic("Conduct Audit", 1.4, idx=1)],
        [],
        strong_support_count=6,
        strong_support_score=0.78,
        strong_confirmed_support_count=4,
        strong_confirmed_support_score=0.70,
        moderate_support_count=2,
        moderate_support_score=0.45,
        strong_implied_support_count=8,
        strong_implied_support_score=0.75,
    )

    assert _row(result, "Conduct Audit")["decision_bucket_hint"] == "primary_candidate"


def test_policy_strong_semantic_rank_controls_primary_window() -> None:
    semantics = [_semantic(f"Stream {idx}", 1.5 - idx * 0.01, idx=idx) for idx in range(8)]
    policy = CandidateMergePolicy(strong_semantic_rank=2, related_semantic_rank=10)

    result = merge_candidate_sources(semantics, [], policy=policy)

    assert _row(result, "Stream 0")["evidence_tier"] == "strong_semantic"
    assert _row(result, "Stream 1")["evidence_tier"] == "strong_semantic"
    assert _row(result, "Stream 2")["evidence_tier"] == "related_semantic"


def test_debug_fields_are_populated_for_ui_compatibility() -> None:
    result = merge_candidate_sources(
        [_semantic("Configure Price and Quote", 1.4, idx=1)],
        [_historical("Configure Price and Quote", direct=1, tickets=["IDMT-1", "IDMT-2"])],
    )

    row = _row(result, "Configure Price and Quote")
    assert row["historical_strength"] > 0
    assert row["ranking_score"] > 0
    assert row["candidate_lane"] in {"confirmed_direct", "historical_recall", "semantic_direct", "weak_noise"}
    assert "candidate_status" in row
