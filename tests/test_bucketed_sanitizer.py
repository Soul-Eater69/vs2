from __future__ import annotations

from vs_app.modules.rag.ranking.reranker import sanitize_bucketed_selection


def _candidate(
    name: str,
    *,
    semantic: bool = False,
    historical: bool = False,
    semantic_score: float = 0.0,
    direct_count: int = 0,
    implied_count: int = 0,
    tickets: list[str] | None = None,
) -> dict:
    return {
        "entity_id": name.lower().replace(" ", "-"),
        "entity_name": name,
        "from_semantic": semantic,
        "from_historical": historical,
        "semantic_score": semantic_score,
        "direct_count": direct_count,
        "implied_count": implied_count,
        "support_count": direct_count + implied_count,
        "supporting_ticket_ids": tickets or [],
        "evidence_tier": "strong_semantic" if semantic else "historical_pattern_candidate",
        "decision_bucket_hint": "primary_candidate" if semantic else "historical_candidate",
        "candidate_lane": "semantic_direct" if semantic else "historical_recall",
    }


def test_hallucinated_names_are_dropped() -> None:
    candidates = [_candidate("Manage Member Care", semantic=True, semantic_score=1.4)]
    parsed = {
        "primary_value_streams": [
            {"entity_name": "Manage Member Care", "reason": "ok"},
            {"entity_name": "Totally Made Up", "reason": "hallucinated"},
        ]
    }

    result = sanitize_bucketed_selection(parsed, candidates)

    assert [row["entity_name"] for row in result["primary_value_streams"]] == ["Manage Member Care"]


def test_same_candidate_in_primary_and_related_stays_primary() -> None:
    candidates = [_candidate("Manage Member Care", semantic=True, semantic_score=1.4)]
    parsed = {
        "related_value_streams": [{"entity_name": "Manage Member Care", "reason": "related"}],
        "primary_value_streams": [{"entity_name": "Manage Member Care", "reason": "primary"}],
    }

    result = sanitize_bucketed_selection(parsed, candidates)

    assert [row["entity_name"] for row in result["primary_value_streams"]] == ["Manage Member Care"]
    assert result["related_value_streams"] == []


def test_same_candidate_in_related_and_historical_implied_stays_related() -> None:
    candidates = [_candidate("Manage Member Care", semantic=True, semantic_score=1.0)]
    parsed = {
        "historical_implied_value_streams": [
            {"entity_name": "Manage Member Care", "reason": "historical"}
        ],
        "related_value_streams": [{"entity_name": "Manage Member Care", "reason": "related"}],
    }

    result = sanitize_bucketed_selection(parsed, candidates)

    assert [row["entity_name"] for row in result["related_value_streams"]] == ["Manage Member Care"]
    assert result["historical_implied_value_streams"] == []


def test_output_includes_support_metadata() -> None:
    candidates = [
        _candidate(
            "Manage Member Care",
            semantic=True,
            historical=True,
            semantic_score=1.4,
            direct_count=2,
            tickets=["IDMT-1", "IDMT-2"],
        )
    ]
    parsed = {
        "primary_value_streams": [{"entity_name": "Manage Member Care", "reason": "primary"}]
    }

    result = sanitize_bucketed_selection(parsed, candidates)

    row = result["primary_value_streams"][0]
    expected_keys = {
        "decision_bucket",
        "evidence_tier",
        "decision_bucket_hint",
        "candidate_lane",
        "from_semantic",
        "from_historical",
        "semantic_score",
        "supporting_ticket_ids",
        "historical_reasons",
        "current_card_support",
        "semantic_support",
        "historical_pattern_support",
        "official_jira_attached",
        "human_verification_status",
    }
    assert expected_keys.issubset(row)
    assert row["from_semantic"] is True
    assert row["from_historical"] is True
    assert row["supporting_ticket_ids"] == ["IDMT-1", "IDMT-2"]


def test_official_jira_attached_is_true_for_official_label_match() -> None:
    candidates = [_candidate("Manage Member Care", semantic=True, semantic_score=1.4)]
    parsed = {
        "primary_value_streams": [{"entity_name": "Manage Member Care", "reason": "primary"}]
    }

    result = sanitize_bucketed_selection(
        parsed,
        candidates,
        official_labels=["Manage Member Care"],
    )

    assert result["primary_value_streams"][0]["official_jira_attached"] is True


def test_official_jira_attached_is_false_when_label_set_does_not_match() -> None:
    candidates = [_candidate("Manage Member Care", semantic=True, semantic_score=1.4)]
    parsed = {
        "primary_value_streams": [{"entity_name": "Manage Member Care", "reason": "primary"}]
    }

    result = sanitize_bucketed_selection(
        parsed,
        candidates,
        official_labels=["Discover Business Insights"],
    )

    assert result["primary_value_streams"][0]["official_jira_attached"] is False
