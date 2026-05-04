from __future__ import annotations

import asyncio
from types import SimpleNamespace

from vs_app.modules.ingestion.summary import text_consolidator


class _FakeJiraClient:
    async def download_attachment(self, _attachment: dict) -> bytes:
        return b"fake bytes"


def test_text_consolidator_uses_only_jira_body_attachments_and_comments(monkeypatch) -> None:
    monkeypatch.setattr(
        text_consolidator,
        "_extract_bytes_to_text",
        lambda *_args, **_kwargs: (
            "This document explains the implementation approach, impacted teams, "
            "operational workflow, rollout details, risks, dependencies, expected "
            "member outcomes, servicing changes, reporting needs, launch sequencing, "
            "governance checkpoints, and measurable adoption indicators for the "
            "historical ingestion summary."
        ),
    )

    ticket = {
        "key": "IDMT-1",
        "fields": {
            "description": "Business problem and requested outcome are documented here.",
            "attachment": [
                {
                    "id": "1",
                    "filename": "initiative.pdf",
                    "content": "https://jira.example/attachment/1",
                    "size": 1024,
                }
            ],
            "comment": {
                "comments": [
                    {
                        "author": {"displayName": "Product Owner"},
                        "body": (
                            "This comment adds enough implementation context for "
                            "summary ingestion and should be retained by the pipeline."
                        ),
                    }
                ]
            },
        },
    }

    text = asyncio.run(
        text_consolidator.consolidate_ticket_text(
            ticket,
            _FakeJiraClient(),
            SimpleNamespace(max_documents=4),
        )
    )

    assert "[DESCRIPTION]" in text
    assert "[DOCUMENT: initiative.pdf]" in text
    assert "[COMMENT 1]" in text
    assert "[LINKED DOCUMENT]" not in text
    assert "[LINKED DOCUMENTS - CONTENT UNAVAILABLE]" not in text


def test_text_consolidator_has_no_sharepoint_helpers() -> None:
    assert not hasattr(text_consolidator, "_resolve_sharepoint_links")
    assert not hasattr(text_consolidator, "_fetch_sharepoint_text")
    assert not hasattr(text_consolidator, "_is_sharepoint")
