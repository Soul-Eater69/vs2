from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_rag_batch import compute_official_agreement_metrics, supervision_quality_for_labels


def test_related_and_historical_are_not_primary_false_positives() -> None:
    metrics = compute_official_agreement_metrics(
        ["A"],
        ["A"],
        related=["B"],
        historical_implied=["C"],
    )

    assert metrics["official_primary_precision"] == 1.0
    assert metrics["unlabeled_primary_candidates"] == []
    assert metrics["unlabeled_related_candidates"] == ["B"]
    assert metrics["unlabeled_historical_implied_candidates"] == ["C"]


def test_top1_and_recall_at_3_use_primary_order() -> None:
    metrics = compute_official_agreement_metrics(["A", "B", "C"], ["B", "C", "D"])

    assert metrics["official_top1_match"] is False
    assert metrics["official_recall_at_3"] == 0.6667


def test_sparse_single_label_segmentation() -> None:
    assert supervision_quality_for_labels([]) == "missing"
    assert supervision_quality_for_labels(["A"]) == "sparse_single_label"
    assert supervision_quality_for_labels(["A", "B"]) == "multi_label"
