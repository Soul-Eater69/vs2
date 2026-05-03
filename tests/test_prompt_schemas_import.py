from __future__ import annotations


def test_prompt_schema_imports() -> None:
    from vs_app.modules.prompts.loader import (
        BucketedValueStreamSelectionResult,
        SelectedValueStream,
        SelectionResult,
    )

    assert BucketedValueStreamSelectionResult is not None
    assert SelectedValueStream is not None
    assert SelectionResult is not None


def test_bucketed_schema_default_buckets_are_empty_lists() -> None:
    from vs_app.modules.prompts.schemas import BucketedValueStreamSelectionResult

    instance = BucketedValueStreamSelectionResult()
    assert instance.primary_value_streams == []
    assert instance.related_value_streams == []
    assert instance.historical_implied_value_streams == []
    assert instance.needs_review_value_streams == []
    assert instance.rejected_historical_patterns == []
