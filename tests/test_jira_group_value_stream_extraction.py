from __future__ import annotations

from vs_app.modules.ingestion.value_stream_labels.helpers import clean_value_stream_name
from vs_app.modules.ingestion.value_stream_labels.theme_extraction import (
    extract_themes,
    resolve_value_streams,
)


def _implemented_by_group(key: str, summary: str, issue_type: str = "Theme") -> dict:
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
                "issuetype": {"name": issue_type},
            },
        },
    }


def test_clean_group_summary_with_colon_and_dash() -> None:
    raw = "CP 2025 Health Management & Advocacy: Digital GTM - Establish Product Offering"
    assert clean_value_stream_name(raw) == "Establish Product Offering"


def test_clean_group_summary_has_lite() -> None:
    raw = "CP 2025 Health Management & Advocacy: HAS Lite - Manage Invoice and Payment Receipt"
    assert clean_value_stream_name(raw) == "Manage Invoice and Payment Receipt"


def test_clean_group_summary_colon_only() -> None:
    raw = "CP 2026 Women's and Family Health : Manage Member Care"
    assert clean_value_stream_name(raw) == "Manage Member Care"


def test_extract_themes_from_implemented_by_group_link() -> None:
    issuelinks = [
        _implemented_by_group(
            "GROUP-19626",
            "CP 2025 Health Management & Advocacy: Digital GTM - Establish Product Offering",
        )
    ]

    themes = extract_themes(issuelinks)

    assert themes == [
        {
            "key": "GROUP-19626",
            "summary": "Establish Product Offering",
            "summary_raw": "CP 2025 Health Management & Advocacy: Digital GTM - Establish Product Offering",
            "status": "IMPLEMENTED",
            "issue_type": "Theme",
        }
    ]


def test_extract_themes_accepts_group_key_without_theme_issue_type() -> None:
    issuelinks = [
        _implemented_by_group(
            "GROUP-19626",
            "CP 2025 Health Management & Advocacy: Digital GTM - Establish Product Offering",
            issue_type="Task",
        )
    ]

    themes = extract_themes(issuelinks)

    assert themes[0]["key"] == "GROUP-19626"
    assert themes[0]["summary"] == "Establish Product Offering"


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
    assert resolved["official_label_source"] == "jira_implemented_by_group_links"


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


def test_multiple_screenshot_group_links_resolve_value_streams() -> None:
    rows = [
        ("GROUP-19626", "CP 2025 Health Management & Advocacy: Digital GTM - Establish Product Offering"),
        ("GROUP-19631", "CP 2025 Health Management & Advocacy: Digital GTM - Configure Price and Quote"),
        ("GROUP-19633", "CP 2025 Health Management & Advocacy: Digital GTM - Manage Leads and Opportunities"),
        ("GROUP-19639", "CP 2025 Health Management & Advocacy: Digital GTM - Perform Engagement"),
        ("GROUP-19646", "CP 2025 Health Management & Advocacy: Caregiver - Order to Cash"),
        ("GROUP-19655", "CP 2025 Health Management & Advocacy: Caregiver - Discover Business Insights"),
        ("GROUP-19665", "CP 2025 Health Management & Advocacy: HAS Lite - Manage Invoice and Payment Receipt"),
        ("GROUP-19667", "CP 2025 Health Management & Advocacy: HAS Lite - Resolve Request Inquiry"),
    ]

    resolved = resolve_value_streams(
        extract_themes([_implemented_by_group(key, summary) for key, summary in rows]),
        [],
    )

    assert resolved["value_stream_names"] == [
        "Establish Product Offering",
        "Configure, Price, and Quote",
        "Manage Leads and Opportunities",
        "Perform Engagement",
        "Order to Cash for Group Coverage",
        "Discover Business Insights",
        "Manage Invoice and Payment Receipt",
        "Resolve Request-Inquiry",
    ]
