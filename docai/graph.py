"""LangGraph orchestration.

    ingest -> ocr -> [retry?] -> extract -> validate -> decide -> (review | done)

The graph earns its place at exactly one point: the conditional edge after OCR.
A document that comes back with weak recognition is re-ingested with different
preprocessing and re-read, rather than being pushed through extraction to
produce confident nonsense. Everything else is a straight line, and the code
says so instead of pretending otherwise.

State is a TypedDict rather than the pydantic result model because LangGraph
merges partial updates from each node; `PipelineResult` is assembled at the
end.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

from docai.agents import extraction as extraction_agent
from docai.agents import ingestion
from docai.agents import ocr as ocr_agent
from docai.agents import validation as validation_agent
from docai.config import settings
from docai.schemas import (
    AgentTrace,
    Decision,
    DocType,
    Extraction,
    OCRResult,
    PipelineResult,
    Provenance,
    Script,
    Validation,
)


def _append(left: list, right: list) -> list:
    return (left or []) + (right or [])


class PipelineState(TypedDict, total=False):
    doc_id: str
    source_path: str
    script_hint: Script | None
    doc_type_hint: DocType | None
    prefer_llm: bool

    image: Any
    provenance: Provenance
    ocr: OCRResult
    script: Script
    route_reason: str
    route_degraded: bool
    doc_type: DocType
    extraction: Extraction
    validation: Validation

    retries: int
    aggressive_preprocess: bool
    decision: Decision
    confidence: float
    needs_human_review: bool

    trace: Annotated[list[AgentTrace], _append]
    errors: Annotated[list[str], _append]
    started_at: float


# ----------------------------------------------------------------------- nodes

def node_ingest(state: PipelineState) -> dict:
    start = time.perf_counter()
    aggressive = state.get("aggressive_preprocess", False)
    try:
        image, provenance = ingestion.preprocess(
            state["source_path"],
            do_denoise=not aggressive,      # denoise can erase thin strokes;
            do_contrast=True,               # on retry we keep them instead
        )
    except Exception as exc:
        return {
            "errors": [f"ingestion failed: {exc}"],
            "trace": [AgentTrace(agent="ingestion", status="error", detail=str(exc))],
        }
    detail = ", ".join(provenance.operations) or "no-op"
    if aggressive:
        detail += " (retry: denoise disabled)"
    return {
        "image": image,
        "provenance": provenance,
        "trace": [AgentTrace(agent="ingestion", status="ok", detail=detail,
                             latency_ms=(time.perf_counter() - start) * 1000)],
    }


def node_ocr(state: PipelineState) -> dict:
    start = time.perf_counter()
    if state.get("image") is None:
        return {"trace": [AgentTrace(agent="ocr", status="skipped",
                                     detail="no image from ingestion")]}
    outcome = ocr_agent.run(state["image"], state.get("script_hint"))
    detail = (
        f"{outcome.route.provider.name} | script={outcome.script.value} "
        f"({outcome.script_source}) | {len(outcome.result.blocks)} blocks "
        f"| conf {outcome.result.mean_confidence:.2f} | {outcome.route.reason}"
    )
    if outcome.escalated:
        detail += " | ESCALATED to a metered vision model"
    elif outcome.disagreement:
        detail += " | WARNING page not explained by the local engine"
    return {
        "ocr": outcome.result,
        "script": outcome.script,
        "route_reason": outcome.route.reason,
        "route_degraded": outcome.route.degraded,
        "trace": [AgentTrace(agent="ocr", status="ok", detail=detail,
                             latency_ms=(time.perf_counter() - start) * 1000)],
        "errors": [outcome.result.error] if outcome.result.error else [],
    }


def node_extract(state: PipelineState) -> dict:
    start = time.perf_counter()
    ocr = state.get("ocr")
    if ocr is None or not ocr.blocks:
        return {"trace": [AgentTrace(agent="extraction", status="skipped",
                                     detail="no OCR output to extract from")]}
    ex = extraction_agent.run(
        ocr,
        state.get("script", Script.LATIN),
        state.get("doc_type_hint"),
        prefer_llm=state.get("prefer_llm", True),
    )
    filled = sum(1 for v in ex.payload().values() if v not in (None, "", [], {}))
    return {
        "extraction": ex,
        "doc_type": ex.doc_type,
        "trace": [AgentTrace(
            agent="extraction", status="ok",
            detail=f"{ex.method} | type={ex.doc_type.value} | {filled} fields populated",
            latency_ms=(time.perf_counter() - start) * 1000)],
    }


def node_validate(state: PipelineState) -> dict:
    start = time.perf_counter()
    ex, ocr = state.get("extraction"), state.get("ocr")
    if ex is None or ocr is None:
        return {"trace": [AgentTrace(agent="validation", status="skipped",
                                     detail="nothing extracted to validate")]}
    v = validation_agent.run(state["image"], ex, ocr, state.get("source_path"))
    return {
        "validation": v,
        "trace": [AgentTrace(
            agent="validation", status="ok",
            detail=(f"{len(v.checks_run)} checks, {len(v.flags)} flags, "
                    f"authenticity {v.authenticity_score:.2f} -> {v.decision.value}"),
            latency_ms=(time.perf_counter() - start) * 1000)],
    }


def node_decide(state: PipelineState) -> dict:
    """Fuse document authenticity with how much we trust our own reading."""
    v = state.get("validation")
    ocr = state.get("ocr")
    ex = state.get("extraction")

    authenticity = v.authenticity_score if v else 0.0
    read_quality = ocr.mean_confidence if ocr and ocr.blocks else 0.0
    completeness = 0.0
    if ex is not None:
        payload = ex.payload()
        if payload:
            completeness = sum(
                1 for value in payload.values() if value not in (None, "", [], {})
            ) / len(payload)

    confidence = round(0.5 * authenticity + 0.3 * read_quality + 0.2 * completeness, 4)
    decision = v.decision if v else Decision.REVIEW

    reasons: list[str] = []
    if state.get("route_degraded"):
        # We knowingly ran an engine outside its competence; never auto-accept.
        decision = Decision.REVIEW if decision is Decision.ACCEPT else decision
        reasons.append("OCR engine ran outside its supported script")
    if confidence < settings().confidence_threshold and decision is Decision.ACCEPT:
        decision = Decision.REVIEW
        reasons.append(f"confidence {confidence:.2f} below {settings().confidence_threshold:.2f}")
    if state.get("errors"):
        reasons.append(f"{len(state['errors'])} pipeline error(s)")

    return {
        "decision": decision,
        "confidence": confidence,
        "needs_human_review": decision is not Decision.ACCEPT,
        "trace": [AgentTrace(
            agent="orchestrator", status="ok",
            detail=(f"confidence {confidence:.2f} "
                    f"(authenticity {authenticity:.2f}, read {read_quality:.2f}, "
                    f"completeness {completeness:.2f}) -> {decision.value}"
                    + (" | " + "; ".join(reasons) if reasons else "")))],
    }


def node_human_review(state: PipelineState) -> dict:
    """Escalation stub - the seam where a real review queue would attach."""
    from docai.rules.engine import ADVISORY

    v = state.get("validation")

    # Cite something that actually drove the decision. Flags are sorted by
    # weight, so flags[0] is often an advisory forensic whose own message says
    # it does not affect the outcome - a confusing thing to hand a reviewer as
    # the reason their document was held.
    top = "low confidence"
    if state.get("route_degraded"):
        top = "OCR ran outside its supported script, so the read is not trustworthy"
    elif v and v.flags:
        deciding = [f for f in v.flags if f.weight > 0 and f.code not in ADVISORY]
        if deciding:
            top = deciding[0].message
        else:
            top = (f"no single flag was decisive; confidence "
                   f"{state.get('confidence', 0.0):.2f} below threshold")

    return {
        "trace": [AgentTrace(
            agent="human-review", status="ok",
            detail=f"queued for manual review; leading reason: {top}")],
    }


# ------------------------------------------------------------------ conditions

def should_retry_ocr(state: PipelineState) -> str:
    ocr = state.get("ocr")
    retries = state.get("retries", 0)
    if retries >= settings().max_retries:
        return "extract"
    if ocr is None or not ocr.blocks:
        return "retry"
    if ocr.mean_confidence < settings().ocr_retry_threshold:
        return "retry"
    return "extract"


def node_prepare_retry(state: PipelineState) -> dict:
    n = state.get("retries", 0) + 1
    return {
        "retries": n,
        "aggressive_preprocess": True,
        "trace": [AgentTrace(
            agent="orchestrator", status="retry",
            detail=f"OCR confidence below threshold; re-ingesting (attempt {n + 1})")],
    }


def route_after_decide(state: PipelineState) -> str:
    return "review" if state.get("needs_human_review") else "done"


# ------------------------------------------------------------------- the graph

def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("ingest", node_ingest)
    g.add_node("ocr", node_ocr)
    g.add_node("prepare_retry", node_prepare_retry)
    g.add_node("extract", node_extract)
    g.add_node("validate", node_validate)
    g.add_node("decide", node_decide)
    g.add_node("human_review", node_human_review)

    g.set_entry_point("ingest")
    g.add_edge("ingest", "ocr")
    g.add_conditional_edges("ocr", should_retry_ocr,
                            {"retry": "prepare_retry", "extract": "extract"})
    g.add_edge("prepare_retry", "ingest")
    g.add_edge("extract", "validate")
    g.add_edge("validate", "decide")
    g.add_conditional_edges("decide", route_after_decide,
                            {"review": "human_review", "done": END})
    g.add_edge("human_review", END)
    return g.compile()


_COMPILED = None


def pipeline():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = build_graph()
    return _COMPILED


def process(
    path: str | Path,
    *,
    doc_id: str | None = None,
    script_hint: Script | None = None,
    doc_type_hint: DocType | None = None,
    prefer_llm: bool = True,
) -> PipelineResult:
    start = time.perf_counter()
    initial: PipelineState = {
        "doc_id": doc_id or Path(path).stem or uuid.uuid4().hex[:12],
        "source_path": str(path),
        "script_hint": script_hint,
        "doc_type_hint": doc_type_hint,
        "prefer_llm": prefer_llm,
        "retries": 0,
        "aggressive_preprocess": False,
        "trace": [],
        "errors": [],
    }
    final = pipeline().invoke(initial)

    return PipelineResult(
        doc_id=final["doc_id"],
        doc_type=final.get("doc_type", DocType.UNKNOWN),
        script=final.get("script", Script.UNKNOWN),
        provenance=final.get("provenance", Provenance()),
        ocr=final.get("ocr"),
        extraction=final.get("extraction"),
        validation=final.get("validation"),
        decision=final.get("decision", Decision.REVIEW),
        confidence=final.get("confidence", 0.0),
        needs_human_review=final.get("needs_human_review", True),
        retries=final.get("retries", 0),
        trace=final.get("trace", []),
        errors=[e for e in final.get("errors", []) if e],
        total_latency_ms=(time.perf_counter() - start) * 1000,
    )
