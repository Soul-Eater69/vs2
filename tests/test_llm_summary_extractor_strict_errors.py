from __future__ import annotations

from types import SimpleNamespace

import pytest

from vs_app.modules.ingestion.summary.llm_summary_extractor import (
    SummaryExtractionError,
    ValueStreamClassificationError,
    classify_ticket_value_streams,
    summarize_ticket,
)


def _cfg(**overrides):
    values = {
        "llm_model": "test-model",
        "strict_value_stream_classification": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("raw", ["", "not json", "{}"])
def test_summary_extractor_raises_for_empty_or_invalid_output(monkeypatch, raw: str) -> None:
    from vs_app.modules.ingestion.summary import llm_summary_extractor

    monkeypatch.setattr(llm_summary_extractor, "complete_text", lambda *_args, **_kwargs: raw)

    with pytest.raises(SummaryExtractionError):
        summarize_ticket("IDMT-1", "Ticket source text.", object(), _cfg())


def test_value_stream_classifier_raises_when_llm_misses_label(monkeypatch) -> None:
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
