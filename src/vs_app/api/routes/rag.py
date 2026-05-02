from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from vs_app.api.dependencies import ApiContainer, get_container
from vs_app.api.schemas.rag_requests import ValueStreamRagRequest
from vs_app.api.schemas.rag_responses import ValueStreamRagResponse
from vs_app.modules.rag.service import ValueStreamRagCommand
from vs_app.modules.rag.service import build_supervision_quality

router = APIRouter(prefix="/rag", tags=["rag"])

_FAISS_DIR = Path(os.environ.get("HISTORICAL_FAISS_DIR", "ticket_data/_faiss"))


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _ground_truth_from_faiss(ticket_id: str) -> list[str]:
    docs_path = _FAISS_DIR / "summary_docs.json"
    if not docs_path.exists():
        return []
    try:
        docs = json.loads(docs_path.read_text(encoding="utf-8"))
        if isinstance(docs, dict):
            docs = docs.get("summaries") or []
        key = ticket_id.strip().lower()
        for doc in docs or []:
            if str(doc.get("ticket_id") or "").strip().lower() == key:
                names = (
                    doc.get("value_stream_names")
                    or doc.get("direct_vs_names")
                    or doc.get("value_stream_labels")
                    or []
                )
                return [str(n).strip() for n in names if str(n).strip()]
    except Exception:
        pass
    return []


def _official_jira_labels_from_faiss(ticket_id: str) -> list[str]:
    return _ground_truth_from_faiss(ticket_id)


def _source_ticket_exclusions(request: ValueStreamRagRequest) -> list[str] | None:
    if not request.exclude_source_ticket_from_historical or not request.ticket_id:
        return None
    return [request.ticket_id]


@router.post("/value-streams/stream")
async def predict_value_streams_stream(
    request: ValueStreamRagRequest,
) -> StreamingResponse:
    async def generate():
        from vs_app.modules.rag.query.views import condense_idea_card, clean_ppt_text
        from vs_app.modules.rag.retrieval.semantic_retriever import retrieve_semantic_candidates
        from vs_app.modules.rag.retrieval.historical_retriever import (
            filter_historical_result,
            retrieve_historical_support,
        )
        from vs_app.modules.rag.augmentation.candidate_merger import merge_candidate_sources
        from vs_app.modules.rag.augmentation.finalizer import deterministic_bucket_fallback, generate_value_streams
        from vs_app.modules.rag.fingerprints import build_rag_debug_fingerprints

        try:
            semantic_top_k = min(max(5, request.top_k_value_streams), 50)
            historical_top_k = min(max(5, request.top_k_historical), 40)
            max_llm_candidates = 50
            faiss_dir = str(_FAISS_DIR)
            official_labels = (
                _official_jira_labels_from_faiss(request.ticket_id)
                if request.ticket_id
                else []
            )

            # Step 1: Extract
            yield _sse("step", {"step": "extract", "label": f"Reading {request.ticket_id or 'idea card'}..."})
            if request.idea_card_text:
                raw_text = request.idea_card_text
            elif request.ticket_id:
                from vs_app.integrations.files.idea_card_extractor import extract_idea_card_text
                raw_text = await asyncio.to_thread(extract_idea_card_text, doc_id=request.ticket_id)
            else:
                raise ValueError("No idea card text or ticket ID provided")

            # Step 2: Condense + semantic VS search run in parallel.
            yield _sse("step", {"step": "prepare", "label": "Condensing and searching VS in parallel..."})
            cleaned_query = await asyncio.to_thread(clean_ppt_text, raw_text)
            condense_task = asyncio.create_task(asyncio.to_thread(condense_idea_card, raw_text))
            semantic_task = asyncio.create_task(asyncio.to_thread(
                retrieve_semantic_candidates,
                cleaned_query,
                top_k=semantic_top_k,
            ))

            query_for_prompt, semantic_candidates = await asyncio.gather(condense_task, semantic_task)

            # Step 3: Historical FAISS
            yield _sse("step", {"step": "historical", "label": "Searching historical FAISS..."})
            exclude_ids = _source_ticket_exclusions(request)
            historical_kwargs = {
                "historical_faiss_dir": faiss_dir,
                "max_ticket_hits": historical_top_k,
            }
            if "exclude_ticket_ids" in inspect.signature(retrieve_historical_support).parameters:
                historical_kwargs["exclude_ticket_ids"] = exclude_ids
            historical = await asyncio.to_thread(
                retrieve_historical_support,
                query_for_prompt or cleaned_query,
                **historical_kwargs,
            )
            historical = filter_historical_result(historical, exclude_ids)

            # Step 4: Merge candidates
            yield _sse("step", {"step": "merge", "label": "Merging semantic and historical candidates..."})
            augmented = merge_candidate_sources(
                semantic_candidates,
                historical.get("historical_value_stream_support", []),
                max_llm_candidates=max_llm_candidates,
                enable_auto_select=request.enable_auto_select,
            )

            # Step 5: Direct + historical LLM selection run in parallel.
            yield _sse("step", {"step": "llm_select", "label": "Running direct and historical LLM passes..."})
            if request.use_llm_finalizer:
                generated = await asyncio.to_thread(
                    generate_value_streams,
                    query_for_prompt=query_for_prompt or cleaned_query,
                    llm_candidates=augmented["llm_candidates"],
                    auto_selected=augmented["auto_selected_value_streams"],
                    historical_ticket_hits=historical.get("historical_ticket_hits", []),
                    enable_rescue=request.enable_rescue,
                    official_jira_labels=official_labels,
                )
            else:
                generated = deterministic_bucket_fallback(
                    augmented["llm_candidates"],
                    official_jira_labels=official_labels,
                )

            # Step 6: Final response assembly
            yield _sse("step", {"step": "finalize", "label": "Finalizing selections..."})
            debug = build_rag_debug_fingerprints(
                cleaned_query=cleaned_query,
                query_for_prompt=query_for_prompt,
                semantic_candidates=semantic_candidates,
                historical_support=historical.get("historical_value_stream_support", []),
                merged_candidates=augmented["merged_candidates"],
                llm_candidates=generated["candidates_used"],
                llm_selected=generated["llm_selected_value_streams"],
                final_selected=generated["primary_value_streams"],
            )

            result_payload = {
                "primary_value_streams": generated["primary_value_streams"],
                "related_value_streams": generated["related_value_streams"],
                "historical_implied_value_streams": generated["historical_implied_value_streams"],
                "needs_review_value_streams": generated["needs_review_value_streams"],
                "rejected_historical_patterns": generated["rejected_historical_patterns"],
                "official_jira_labels": official_labels,
                "supervision_quality": build_supervision_quality(official_labels),
                "selected_value_streams": generated["primary_value_streams"],
                "auto_selected_value_streams": augmented["auto_selected_value_streams"],
                "llm_selected_value_streams": generated["llm_selected_value_streams"],
                "rescued_confirmed_merged_value_streams": generated.get(
                    "rescued_confirmed_merged_value_streams",
                    [],
                ),
                "rescued_historical_gap_fill_value_streams": generated.get(
                    "rescued_historical_gap_fill_value_streams",
                    [],
                ),
                "dropped_historical_gap_fill_value_streams": generated.get(
                    "dropped_historical_gap_fill_value_streams",
                    [],
                ),
                "rejected_candidates": [],
                "semantic_candidate_value_streams": semantic_candidates,
                "historical_candidate_value_streams": historical.get("historical_value_stream_support", []),
                "merged_candidate_value_streams": augmented["merged_candidates"],
                "historical_ticket_hits": historical.get("historical_ticket_hits", []),
                "historical_value_stream_support": historical.get("historical_value_stream_support", []),
                "candidate_value_streams": augmented["merged_candidates"],
                "llm_candidates": generated["candidates_used"],
                "historical_source": historical.get("historical_source", ""),
                "raw_response": generated["raw_response"],
                "direct_llm_output": (
                    generated["raw_response"].get("current_card_pass")
                    if isinstance(generated.get("raw_response"), dict)
                    else None
                ),
                "historical_llm_output": (
                    generated["raw_response"].get("historical_pattern_pass")
                    if isinstance(generated.get("raw_response"), dict)
                    else None
                ),
                "query_preparation": {
                    "cleaned_query": cleaned_query,
                    "query_for_prompt": query_for_prompt,
                },
                "warnings": [],
                "evidence": historical.get("historical_value_stream_support", []),
                "debug": debug,
                "historical_excluded_ticket_ids": exclude_ids or [],
                "ground_truth": official_labels,
            }
            yield _sse("result", result_payload)

        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/value-streams", response_model=ValueStreamRagResponse)
async def predict_value_streams(
    request: ValueStreamRagRequest,
    container: ApiContainer = Depends(get_container),
) -> ValueStreamRagResponse:
    command = ValueStreamRagCommand(
        ticket_id=request.ticket_id,
        idea_card_text=request.idea_card_text,
        source=request.source,
        fetch_count=max(request.top_k_historical, request.top_k_value_streams),
        top_k_historical=request.top_k_historical,
        top_k_value_streams=request.top_k_value_streams,
        use_llm_finalizer=request.use_llm_finalizer,
        exclude_source_ticket_from_historical=request.exclude_source_ticket_from_historical,
        enable_auto_select=request.enable_auto_select,
        enable_rescue=request.enable_rescue,
        official_jira_labels=(
            _official_jira_labels_from_faiss(request.ticket_id)
            if request.ticket_id
            else []
        ),
    )
    result = await container.rag.analyze(command)
    response = ValueStreamRagResponse.from_result(result)
    if request.ticket_id:
        response.official_jira_labels = _official_jira_labels_from_faiss(request.ticket_id)
        response.ground_truth = response.official_jira_labels
        response.supervision_quality = build_supervision_quality(response.official_jira_labels)
    return response
