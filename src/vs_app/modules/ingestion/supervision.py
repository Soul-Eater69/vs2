"""Derived supervision metadata helpers."""

from __future__ import annotations


def derive_supervision_metadata(doc: dict) -> dict:
    labels = list(doc.get("value_stream_names") or [])
    direct = list(doc.get("direct_vs_names") or [])
    implied = list(doc.get("implied_vs_names") or [])

    if not labels:
        quality = "missing"
    elif len(labels) == 1:
        quality = "sparse_single_label"
    else:
        quality = "multi_label"

    return {
        "official_label_count": len(labels),
        "supervision_quality": quality,
        "supervision_is_gold": bool(doc.get("supervision_is_gold", False)),
        "direct_implied_classification_status": (
            "classification_missing"
            if labels and not direct and not implied
            else "ok"
        ),
    }


__all__ = ["derive_supervision_metadata"]
