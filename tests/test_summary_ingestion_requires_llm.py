from __future__ import annotations

import asyncio
from types import SimpleNamespace
from pathlib import Path

import pytest

from vs_app.modules.ingestion.summary.llm_summary_extractor import (
    SummaryExtractionError,
    ValueStreamClassificationError,
    classify_ticket_value_streams,
    summarize_ticket,
)
from vs_app.modules.ingestion.summary.pipeline import ingest_ticket_summary_payload
from vs_app.modules.tickets.documents import TicketSummaryDocument


def _cfg(**overrides):
    values = {
        "llm_model": "test-model",
        "skip_llm_summary": False,
        "strict_value_stream_classification": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_ingest_summary_payload_requires_llm(monkeypatch) -> None:
    async def fake_consolidate(*_args, **_kwargs):
        return "A real ticket body."

    from vs_app.modules.ingestion.summary import pipeline

    monkeypatch.setattr(pipeline, "consolidate_ticket_text", fake_consolidate)

    with pytest.raises(RuntimeError, match="LLM client is required"):
        asyncio.run(
            ingest_ticket_summary_payload(
                ticket_data={"key": "IDMT-1"},
                jira_client=object(),
                llm_client=None,
                cfg=_cfg(),
            )
        )


def test_ingest_summary_payload_rejects_skip_llm(monkeypatch) -> None:
    async def fake_consolidate(*_args, **_kwargs):
        return "A real ticket body."

    from vs_app.modules.ingestion.summary import pipeline

    monkeypatch.setattr(pipeline, "consolidate_ticket_text", fake_consolidate)

    with pytest.raises(RuntimeError, match="skip_llm_summary=True is not allowed"):
        asyncio.run(
            ingest_ticket_summary_payload(
                ticket_data={"key": "IDMT-1"},
                jira_client=object(),
                llm_client=object(),
                cfg=_cfg(skip_llm_summary=True),
            )
        )


@pytest.mark.parametrize("raw", ["", "not json", "{}"])
def test_llm_empty_or_invalid_summary_response_errors(monkeypatch, raw: str) -> None:
    from vs_app.modules.ingestion.summary import llm_summary_extractor

    monkeypatch.setattr(llm_summary_extractor, "complete_text", lambda *_args, **_kwargs: raw)

    with pytest.raises(SummaryExtractionError):
        summarize_ticket("IDMT-1", "A real ticket body.", object(), _cfg())


def test_direct_implied_classification_requires_all_labels(monkeypatch) -> None:
    from vs_app.modules.ingestion.summary import llm_summary_extractor

    monkeypatch.setattr(
        llm_summary_extractor,
        "complete_text",
        lambda *_args, **_kwargs: (
            '{"value_streams":[{"vs_name":"Issue Payment",'
            '"inference_type":"direct","reason":"Payment workflow."}]}'
        ),
    )

    with pytest.raises(ValueStreamClassificationError, match="missed labels"):
        classify_ticket_value_streams(
            ticket_id="IDMT-1",
            consolidated_text="Payment and member care workflow.",
            value_stream_ids=["GROUP-1", "GROUP-2"],
            value_stream_names=["Issue Payment", "Manage Member Care"],
            label_source="jira_implemented_by_group_links",
            llm_client=object(),
            cfg=_cfg(),
        )


def test_direct_implied_classification_requires_llm_when_labeled() -> None:
    with pytest.raises(ValueStreamClassificationError, match="LLM client required"):
        classify_ticket_value_streams(
            ticket_id="IDMT-1",
            consolidated_text="Payment workflow.",
            value_stream_ids=["GROUP-1"],
            value_stream_names=["Issue Payment"],
            label_source="jira_implemented_by_group_links",
            llm_client=None,
            cfg=_cfg(),
        )


def test_production_summary_pipeline_does_not_import_heuristic_summary() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    matches = [
        path
        for path in src_root.rglob("*.py")
        if "heuristic_summary" in path.read_text(encoding="utf-8")
    ]

    assert matches == []


def test_summary_index_doc_omits_derived_supervision_metadata() -> None:
    doc = TicketSummaryDocument(
        ticket_id="IDMT-1",
        summary_text="Summary.",
        business_problem="Problem.",
        business_capability="Capability.",
        key_terms=[],
        value_stream_names=["Issue Payment"],
        direct_vs_names=["Issue Payment"],
    ).to_index_doc()

    assert "official_label_count" not in doc
    assert "supervision_quality" not in doc
    assert "direct_implied_classification_status" not in doc
    assert "label_source" not in doc
