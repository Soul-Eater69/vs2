from __future__ import annotations

from vs_app.modules.rag.retrieval.historical_retriever import (
    _build_support_from_faiss_hits,
    _extract_hit_value_stream_support,
)


def test_historical_support_prefers_direct_and_implied_classification() -> None:
    rows = _extract_hit_value_stream_support(
        {
            "direct_vs_names": ["Manage Member Care"],
            "implied_vs_names": ["Issue Payment", "Manage Member Care"],
            "value_stream_names": ["Ignored Fallback"],
        }
    )

    assert [(row["entity_name"], row["inference_type"]) for row in rows] == [
        ("Manage Member Care", "direct"),
        ("Issue Payment", "implied"),
    ]


def test_historical_support_falls_back_to_official_unclassified() -> None:
    rows = _extract_hit_value_stream_support(
        {
            "direct_vs_names": [],
            "implied_vs_names": [],
            "value_stream_names": ["Order to Cash"],
            "value_stream_ids": ["vs-order"],
        }
    )

    assert rows == [
        {
            "entity_name": "Order to Cash",
            "entity_id": "vs-order",
            "inference_type": "official_unclassified",
            "label_source": "",
            "per_ticket_weight": 1.0,
        }
    ]


def test_historical_support_aggregates_official_unclassified_counts() -> None:
    support = _build_support_from_faiss_hits(
        [
            {
                "ticket_id": "IDMT-1",
                "best_score": 0.7,
                "summary_preview": "billing workflow",
                "value_stream_names": ["Order to Cash"],
            },
            {
                "ticket_id": "IDMT-2",
                "best_score": 0.6,
                "summary_preview": "order workflow",
                "value_stream_names": ["Order to Cash"],
            },
        ]
    )

    assert support[0]["entity_name"] == "Order to Cash"
    assert support[0]["official_unclassified_count"] == 2
    assert support[0]["weighted_official_unclassified_count"] == 2.0
    assert "/ official_unclassified]" in support[0]["historical_reasons"][0]


def test_historical_hit_with_no_labels_contributes_no_support() -> None:
    assert _extract_hit_value_stream_support({}) == []
