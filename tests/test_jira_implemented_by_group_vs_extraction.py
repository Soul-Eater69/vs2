from __future__ import annotations

from vs_app.modules.ingestion.value_stream_labels.theme_extraction import (
    extract_themes,
    resolve_value_streams,
)
from vs_app.modules.ingestion.value_stream_labels.value_stream_mapping import (
    merge_value_stream_mappings,
)


def _implemented_by_group(key: str, summary: str) -> dict:
    return {
        "type": {
            "name": "Implements",
            "inward": "implemented by",
            "outward": "implements",
        },
        "inwardIssue": {
            "key": key,
            "fields": {
                "summary": summary,
                "status": {"name": "IMPLEMENTED"},
                "issuetype": {"name": "Theme"},
            },
        },
    }


def test_implemented_by_group_theme_resolves_value_stream() -> None:
    issuelinks = [
        _implemented_by_group(
            "GROUP-22222",
            "CP 2026 Women's and Family Health : Manage Member Care",
        )
    ]

    themes = extract_themes(issuelinks)
    resolved = resolve_value_streams(themes, issuelinks)

    assert resolved["value_stream_names"] == ["Manage Member Care"]
    assert resolved["value_stream_ids"] == ["GROUP-22222"]
    assert resolved["linked_value_streams"][0]["name"] == "Manage Member Care"
    assert resolved["linked_value_streams"][0]["source"] == "jira_implemented_by_group_links"


def test_multiple_idmt_19761_group_links_resolve_value_streams() -> None:
    expected_names = [
        "Manage Utilization Management Program",
        "Order to Cash for Group Coverage",
        "Onboard Partner",
        "Perform Engagement",
        "Resolve Request-Inquiry",
        "Discover Business Insights",
        "Establish Product Offering",
        "Configure, Price, and Quote",
        "Manage Leads and Opportunities",
        "Manage Member Care",
        "Manage Invoice and Payment Receipt",
        "Issue Payment",
    ]
    rows = [
        ("GROUP-22223", "CP 2026 Women's and Family Health : Manage Utilization Management Program"),
        ("GROUP-22220", "CP 2026 Women's and Family Health : Order to Cash"),
        ("GROUP-22221", "CP 2026 Women's and Family Health : Onboard Partner"),
        ("GROUP-22224", "CP 2026 Women's and Family Health : Perform Engagement"),
        ("GROUP-22225", "CP 2026 Women's and Family Health : Resolve Request Inquiry"),
        ("GROUP-22228", "CP 2026 Women's and Family Health : Discover Business Insights"),
        ("GROUP-22217", "CP 2026 Women's and Family Health : Establish Product Offering"),
        ("GROUP-22218", "CP 2026 Women's and Family Health : Configure Price and Quote"),
        ("GROUP-22219", "CP 2026 Women's and Family Health : Manage Leads and opportunities"),
        ("GROUP-22222", "CP 2026 Women's and Family Health : Manage Member Care"),
        ("GROUP-22226", "CP 2026 Women's and Family Health : Manage Invoice and Payment"),
        ("GROUP-22227", "CP 2026 Women's and Family Health : Issue Payment"),
    ]
    issuelinks = [_implemented_by_group(key, summary) for key, summary in rows]

    resolved = resolve_value_streams(extract_themes(issuelinks), issuelinks)

    assert resolved["value_stream_names"] == expected_names
    assert resolved["value_stream_ids"] == [key for key, _summary in rows]


def test_explicit_value_stream_and_implemented_by_links_merge_by_name() -> None:
    merged = merge_value_stream_mappings(
        {
            "vs_ids": ["VS-1"],
            "vs_names": ["Issue Payment"],
            "vs_statuses": ["Active"],
            "linked_value_streams": [
                {
                    "id": "VS-1",
                    "name": "Issue Payment",
                    "status": "Active",
                    "source": "jira_issuelinks",
                }
            ],
            "label_source": "jira_issuelinks",
        },
        {
            "vs_ids": ["GROUP-22227"],
            "vs_names": ["Issue Payment"],
            "vs_statuses": ["IMPLEMENTED"],
            "linked_value_streams": [
                {
                    "id": "GROUP-22227",
                    "name": "Issue Payment",
                    "status": "IMPLEMENTED",
                    "source": "jira_implemented_by_group_links",
                }
            ],
            "label_source": "jira_implemented_by_group_links",
        },
    )

    assert merged["vs_names"] == ["Issue Payment"]
    assert merged["vs_ids"] == ["VS-1"]
    assert merged["label_source"] == "jira_issuelinks+jira_implemented_by_group_links"
