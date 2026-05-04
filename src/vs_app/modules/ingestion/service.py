"""Ingestion service facade.

Orchestrates: Jira ticket selection -> normalized ticket -> summary pipeline.
"""

from __future__ import annotations

from typing import Any

from .schemas import IngestTicketCommand, IngestTicketResult


class IngestionService:
    """Builds a ticket source, runs summary ingestion, returns results."""

    def __init__(
        self,
        ticket_source_factory: Any,
        summary_pipeline: Any,
        debug_writer: Any | None = None,
    ) -> None:
        self.ticket_source_factory = ticket_source_factory
        self.summary_pipeline = summary_pipeline
        self.debug_writer = debug_writer

    async def ingest_ticket(self, command: IngestTicketCommand) -> IngestTicketResult:
        async with self.ticket_source_factory.build(command.source) as ticket_source:
            ticket = await ticket_source.get_ticket(command.ticket_id)

        summary = await self.summary_pipeline.run(ticket)
        summary_doc = (
            summary.to_index_doc() if hasattr(summary, "to_index_doc") else summary
        )

        return IngestTicketResult(
            ticket_id=command.ticket_id,
            summary=summary_doc,
            errors=[],
        )


__all__ = [
    "IngestTicketCommand",
    "IngestTicketResult",
    "IngestionService",
]
