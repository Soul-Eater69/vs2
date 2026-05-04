"""Canonical ingestion command/result schemas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class IngestTicketCommand:
    ticket_id: str
    source: str = "jira"


@dataclass(slots=True)
class IngestTicketResult:
    ticket_id: str
    summary: dict | None = None
    errors: list[str] | None = None


__all__ = ["IngestTicketCommand", "IngestTicketResult"]
