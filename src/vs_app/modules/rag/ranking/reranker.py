from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from typing import List

logger = logging.getLogger(__name__)

BUCKET_ORDER = [
    "primary_value_streams",
    "related_value_streams",
    "historical_implied_value_streams",
    "needs_review_value_streams",
]


def sanitize_selected(parsed: dict, candidates: List[dict]) -> dict:
    """Match LLM-selected VS names back to valid candidates."""
    logger.info(
        "[SANITIZE] %d selections vs %d candidates",
        len(parsed.get("selected_value_streams") or []),
        len(candidates),
    )

    by_name = {candidate.get("entity_name", "").strip().lower(): candidate for candidate in candidates if candidate.get("entity_name")}
    by_id = {
        str(candidate.get("entity_id") or "").strip().lower(): candidate
        for candidate in candidates
        if str(candidate.get("entity_id") or "").strip()
    }

    def _norm(text: str) -> str:
        text = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower().strip())
        return re.sub(r"\s+", " ", text).strip()

    by_norm = {_norm(candidate["entity_name"]): candidate for candidate in candidates if candidate.get("entity_name")}

    selected: List[dict] = []
    for row in parsed.get("selected_value_streams") or []:
        raw_name = str(row.get("entity_name") or row.get("name") or "").strip()
        raw_id = str(row.get("entity_id") or "").strip().lower()

        if not raw_name:
            continue

        candidate = None
        method = "none"

        if raw_id and raw_id in by_id:
            candidate = by_id[raw_id]
            method = "entity_id"

        if candidate is None and raw_name.lower() in by_name:
            candidate = by_name[raw_name.lower()]
            method = "exact_name"

        if candidate is None and _norm(raw_name) in by_norm:
            candidate = by_norm[_norm(raw_name)]
            method = "normalized"

        if candidate is None:
            best = None
            best_score = 0.0
            for existing_candidate in candidates:
                candidate_name = str(existing_candidate.get("entity_name") or "").strip()
                if not candidate_name:
                    continue

                score = SequenceMatcher(None, _norm(raw_name), _norm(candidate_name)).ratio()
                if score > best_score:
                    best_score = score
                    best = existing_candidate

            if best and best_score >= 0.75:
                candidate = best
                method = f"fuzzy({best_score:.2f})"

        if candidate is None:
            logger.warning("[SANITIZE] DROPPED: '%s'", raw_name)
            continue

        logger.info(
            "[SANITIZE] KEPT: '%s' -> '%s' via %s",
            raw_name,
            candidate.get("entity_name", "?"),
            method,
        )

        selected.append(
            {
                "entity_id": row.get("entity_id") or candidate.get("entity_id", ""),
                "entity_name": candidate.get("entity_name", raw_name),
                "confidence": float(row.get("confidence", 0.0) or 0.0),
                "reason": str(row.get("reason") or ""),
                "supporting_ticket_ids": row.get("supporting_ticket_ids") or [],
                "supporting_chunk_ids": row.get("supporting_chunk_ids") or [],
            }
        )

    parsed["selected_value_streams"] = selected
    parsed["rejected_candidates"] = parsed.get("rejected_candidates") or []

    logger.info(
        "[SANITIZE] Result: %d kept, %d rejected",
        len(selected),
        len(parsed["rejected_candidates"]),
    )

    return parsed


def sanitize_bucketed_selection(
    parsed: dict,
    candidates: List[dict],
    *,
    official_labels: list[str] | None = None,
) -> dict:
    """Match bucketed LLM output back to candidates and dedupe by bucket strength."""
    by_name, by_id, by_norm = _candidate_indexes(candidates)
    accepted: dict[str, tuple[str, dict]] = {}

    for bucket in BUCKET_ORDER:
        for row in parsed.get(bucket) or []:
            if not isinstance(row, dict):
                continue
            candidate = _match_candidate(row, candidates, by_name, by_id, by_norm)
            if candidate is None:
                logger.warning("[SANITIZE] DROPPED bucketed hallucination: %s", row)
                continue
            key = _candidate_key(candidate)
            if key in accepted:
                continue
            accepted[key] = (bucket, _canonical_bucket_row(row, candidate, bucket, official_labels))

    out = {bucket: [] for bucket in BUCKET_ORDER}
    for bucket, row in accepted.values():
        out[bucket].append(row)

    out["rejected_historical_patterns"] = _sanitize_rejected(
        parsed.get("rejected_historical_patterns") or [],
        candidates,
        by_name,
        by_id,
        by_norm,
    )
    out["rejected_candidates"] = _sanitize_rejected(
        parsed.get("rejected_candidates") or [],
        candidates,
        by_name,
        by_id,
        by_norm,
    )
    return out


def infer_support_levels(candidate: dict, official_labels: list[str] | None = None) -> dict:
    semantic_score = float(candidate.get("semantic_score", 0.0) or 0.0)
    from_semantic = bool(candidate.get("from_semantic"))
    from_historical = bool(candidate.get("from_historical"))
    support_count = int(candidate.get("support_count", 0) or 0)
    direct_count = int(candidate.get("direct_count", 0) or 0)
    implied_count = int(candidate.get("implied_count", 0) or 0)

    if from_semantic and semantic_score >= 1.20:
        current = "strong"
    elif from_semantic:
        current = "medium"
    else:
        current = "weak" if from_historical else "none"

    if direct_count >= 2 or support_count >= 4:
        historical = "strong"
    elif implied_count >= 2 or support_count >= 2:
        historical = "medium"
    elif from_historical:
        historical = "weak"
    else:
        historical = "none"

    normalized_name = _norm(str(candidate.get("entity_name") or ""))
    official_label_set = {_norm(label) for label in (official_labels or []) if str(label).strip()}
    return {
        "current_card_support": current,
        "semantic_support": current if from_semantic else "none",
        "historical_pattern_support": historical,
        "official_jira_attached": normalized_name in official_label_set,
        "human_verification_status": "unreviewed",
    }


def candidate_to_output(
    candidate: dict,
    *,
    decision_bucket: str,
    reason: str = "",
    confidence: float = 0.0,
    official_labels: list[str] | None = None,
) -> dict:
    out = {
        "entity_id": str(candidate.get("entity_id") or "").strip(),
        "entity_name": str(candidate.get("entity_name") or "").strip(),
        "confidence": float(confidence or 0.0),
        "reason": reason or str(candidate.get("evidence_summary") or "").strip(),
        "decision_bucket": decision_bucket,
        "evidence_tier": candidate.get("evidence_tier", ""),
        "decision_bucket_hint": candidate.get("decision_bucket_hint", ""),
        "candidate_lane": candidate.get("candidate_lane", ""),
        "from_semantic": bool(candidate.get("from_semantic")),
        "from_historical": bool(candidate.get("from_historical")),
        "semantic_score": float(candidate.get("semantic_score", 0.0) or 0.0),
        "supporting_ticket_ids": list(candidate.get("supporting_ticket_ids") or [])[:5],
        "supporting_chunk_ids": list(candidate.get("supporting_chunk_ids") or [])[:5],
        "historical_reasons": list(candidate.get("historical_reasons") or [])[:5],
    }
    out.update(infer_support_levels(candidate, official_labels))
    return out


def _candidate_indexes(candidates: List[dict]) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    by_name = {
        str(candidate.get("entity_name") or "").strip().lower(): candidate
        for candidate in candidates
        if candidate.get("entity_name")
    }
    by_id = {
        str(candidate.get("entity_id") or "").strip().lower(): candidate
        for candidate in candidates
        if str(candidate.get("entity_id") or "").strip()
    }
    by_norm = {
        _norm(str(candidate.get("entity_name") or "")): candidate
        for candidate in candidates
        if candidate.get("entity_name")
    }
    return by_name, by_id, by_norm


def _match_candidate(
    row: dict,
    candidates: List[dict],
    by_name: dict[str, dict],
    by_id: dict[str, dict],
    by_norm: dict[str, dict],
) -> dict | None:
    raw_name = str(row.get("entity_name") or row.get("name") or "").strip()
    raw_id = str(row.get("entity_id") or "").strip().lower()
    if raw_id and raw_id in by_id:
        return by_id[raw_id]
    if raw_name.lower() in by_name:
        return by_name[raw_name.lower()]
    normalized = _norm(raw_name)
    if normalized in by_norm:
        return by_norm[normalized]
    best = None
    best_score = 0.0
    for candidate in candidates:
        candidate_name = str(candidate.get("entity_name") or "").strip()
        if not candidate_name:
            continue
        score = SequenceMatcher(None, normalized, _norm(candidate_name)).ratio()
        if score > best_score:
            best = candidate
            best_score = score
    return best if best is not None and best_score >= 0.75 else None


def _canonical_bucket_row(
    row: dict,
    candidate: dict,
    bucket: str,
    official_labels: list[str] | None,
) -> dict:
    bucket_name = {
        "primary_value_streams": "primary",
        "related_value_streams": "related",
        "historical_implied_value_streams": "historical_implied",
        "needs_review_value_streams": "needs_review",
    }.get(bucket, bucket)
    return candidate_to_output(
        candidate,
        decision_bucket=bucket_name,
        reason=str(row.get("reason") or ""),
        confidence=float(row.get("confidence", 0.0) or 0.0),
        official_labels=official_labels,
    )


def _sanitize_rejected(
    rows: list[dict],
    candidates: List[dict],
    by_name: dict[str, dict],
    by_id: dict[str, dict],
    by_norm: dict[str, dict],
) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        candidate = _match_candidate(row, candidates, by_name, by_id, by_norm)
        if candidate is None:
            continue
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "entity_id": str(candidate.get("entity_id") or "").strip(),
                "entity_name": str(candidate.get("entity_name") or "").strip(),
                "reason": str(row.get("reason") or ""),
                "evidence_tier": candidate.get("evidence_tier", ""),
                "decision_bucket_hint": candidate.get("decision_bucket_hint", ""),
            }
        )
    return out


def _candidate_key(candidate: dict) -> str:
    entity_id = str(candidate.get("entity_id") or "").strip().lower()
    if entity_id:
        return f"id:{entity_id}"
    return f"name:{_norm(str(candidate.get('entity_name') or ''))}"


def _norm(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower().strip())
    return re.sub(r"\s+", " ", text).strip()
