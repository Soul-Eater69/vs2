"""Extract themes (value streams) from Jira issue links."""

from __future__ import annotations

from typing import Any, Dict, List

from .helpers import clean_value_stream_name, nested_str_field


def extract_themes(issuelinks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract themes from implementation-style issue links.

    Returns a list of theme dicts with keys: key, summary, summary_raw, status.
    """
    themes: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for link in issuelinks or []:
        link_type = link.get("type", {}) or {}

        if _looks_like_implementation(link_type.get("outward")) and "outwardIssue" in link:
            _append_theme(themes, seen, link["outwardIssue"])

        if _looks_like_implementation(link_type.get("inward")) and "inwardIssue" in link:
            _append_theme(themes, seen, link["inwardIssue"])

        if _looks_like_implementation(link_type.get("name")):
            if "outwardIssue" in link:
                _append_theme(themes, seen, link["outwardIssue"])
            if "inwardIssue" in link:
                _append_theme(themes, seen, link["inwardIssue"])

    return themes


def resolve_value_streams(
    themes: List[Dict[str, Any]],
    issuelinks: List[Dict[str, Any]],
    llm_client: Any | None = None,
) -> Dict[str, Any]:
    """Resolve canonical value stream names from GROUP/THEME links first."""
    from .value_stream_mapping import resolve_theme_value_stream_mapping

    mapping = resolve_theme_value_stream_mapping(themes, llm_client=llm_client)
    if mapping["value_stream_names"]:
        return mapping

    from .link_classification import classify_links
    from .value_stream_mapping import resolve_value_stream_mapping

    fallback = resolve_value_stream_mapping(
        {},
        classify_links(issuelinks),
        llm_client=llm_client,
    )
    label_source = str(fallback.get("label_source") or "jira_issuelinks")
    return {
        "value_stream_names": list(fallback.get("vs_names") or []),
        "value_stream_ids": list(fallback.get("vs_ids") or []),
        "value_stream_statuses": list(fallback.get("vs_statuses") or []),
        "linked_value_streams": list(fallback.get("linked_value_streams") or []),
        "official_label_source": label_source,
        "value_stream_label_source": label_source,
    }


def _looks_like_implementation(value: Any) -> bool:
    return "implement" in str(value or "").lower()


def _append_theme(
    themes: List[Dict[str, Any]],
    seen: set[tuple[str, str]],
    issue: Dict[str, Any],
) -> None:
    fields = issue.get("fields", {}) or {}
    key = str(issue.get("key") or "")
    summary_raw = str(fields.get("summary") or "")
    issue_type = nested_str_field(fields, "issuetype", "name")
    status = nested_str_field(fields, "status", "name")

    if not key and not summary_raw:
        return

    looks_like_group_key = key.upper().startswith("GROUP-")
    looks_like_theme_type = "theme" in issue_type.lower()
    looks_like_group_type = "group" in issue_type.lower()

    if not (looks_like_group_key or looks_like_theme_type or looks_like_group_type):
        return

    cleaned_summary = clean_value_stream_name(summary_raw)
    if not cleaned_summary:
        return

    dedupe_key = (key, summary_raw)
    if dedupe_key in seen:
        return
    seen.add(dedupe_key)
    themes.append({
        "key": key,
        "summary": cleaned_summary,
        "summary_raw": summary_raw,
        "status": status,
        "issue_type": issue_type,
    })
