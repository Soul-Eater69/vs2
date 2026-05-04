"""Canonical ingestion routing pipeline."""

from __future__ import annotations

from typing import Any, Optional

from vs_app.modules.tickets.documents import TicketSummaryDocument

from .summary.pipeline import ingest_ticket_summary, ingest_ticket_summary_payload

IngestionResult = TicketSummaryDocument


async def ingest_ticket(
    ticket_key: str,
    jira_client: Any,
    llm_client: Optional[Any] = None,
    embedding_client: Optional[Any] = None,
    cfg: Optional[Any] = None,
) -> IngestionResult:
    """Fetch a ticket and run the summary ingestion pipeline."""
    return await ingest_ticket_summary(
        ticket_key=ticket_key,
        jira_client=jira_client,
        llm_client=llm_client,
        embedding_client=embedding_client,
        cfg=cfg,
    )


async def ingest_ticket_payload(
    ticket_data: dict,
    jira_client: Any,
    llm_client: Optional[Any] = None,
    embedding_client: Optional[Any] = None,
    cfg: Optional[Any] = None,
) -> IngestionResult:
    """Run summary ingestion on an already-fetched ticket payload."""
    return await ingest_ticket_summary_payload(
        ticket_data=ticket_data,
        jira_client=jira_client,
        llm_client=llm_client,
        embedding_client=embedding_client,
        cfg=cfg,
    )


__all__ = [
    "IngestionResult",
    "ingest_ticket",
    "ingest_ticket_payload",
]
