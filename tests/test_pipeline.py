"""Graph wiring, orchestration policy, and one end-to-end pass.

The end-to-end test is marked `slow` because it loads the OCR models and reads
a real page. Run the fast suite with `pytest -m "not slow"`.
"""
from __future__ import annotations

import random

import pytest

from docai.config import CORPUS
from docai.graph import (
    PipelineState,
    build_graph,
    node_decide,
    route_after_decide,
    should_retry_ocr,
)
from docai.ocr.registry import route
from docai.schemas import (
    Decision,
    DocType,
    Extraction,
    InvoiceFields,
    OCRResult,
    Script,
    TextBlock,
    Validation,
)

# --------------------------------------------------------------- graph shape

def test_graph_compiles_and_has_every_agent():
    graph = build_graph()
    nodes = set(graph.get_graph().nodes)
    for expected in ("ingest", "ocr", "extract", "validate", "decide",
                     "human_review", "prepare_retry"):
        assert expected in nodes


# ------------------------------------------------------------- retry policy

def _ocr(confidence: float, blocks: int = 5) -> OCRResult:
    return OCRResult(engine="stub", blocks=[
        TextBlock(text="x", confidence=confidence, box=(0, i * 10, 20, i * 10 + 8))
        for i in range(blocks)
    ])


def test_retries_when_ocr_confidence_is_poor():
    state: PipelineState = {"ocr": _ocr(0.2), "retries": 0}
    assert should_retry_ocr(state) == "retry"


def test_does_not_retry_on_good_ocr():
    state: PipelineState = {"ocr": _ocr(0.95), "retries": 0}
    assert should_retry_ocr(state) == "extract"


def test_retry_budget_is_respected():
    state: PipelineState = {"ocr": _ocr(0.01), "retries": 99}
    assert should_retry_ocr(state) == "extract"


def test_empty_ocr_triggers_retry():
    state: PipelineState = {"ocr": OCRResult(engine="stub"), "retries": 0}
    assert should_retry_ocr(state) == "retry"


# ---------------------------------------------------------- decision policy

def _state(**kwargs) -> PipelineState:
    base: PipelineState = {
        "ocr": _ocr(0.95),
        "extraction": Extraction(doc_type=DocType.INVOICE, method="test",
                                 invoice=InvoiceFields(invoice_no="A", total=1.0)),
        "validation": Validation(authenticity_score=1.0, decision=Decision.ACCEPT),
        "errors": [],
    }
    base.update(kwargs)
    return base


def test_clean_document_is_accepted():
    out = node_decide(_state())
    assert out["decision"] is Decision.ACCEPT
    assert out["needs_human_review"] is False


def test_degraded_ocr_route_blocks_auto_accept():
    """We knowingly ran an engine outside its script. Never auto-accept that."""
    out = node_decide(_state(route_degraded=True))
    assert out["decision"] is Decision.REVIEW
    assert out["needs_human_review"] is True


def test_validation_rejection_is_not_overridden():
    out = node_decide(_state(
        validation=Validation(authenticity_score=0.1, decision=Decision.REJECT)))
    assert out["decision"] is Decision.REJECT


def test_low_confidence_downgrades_accept_to_review():
    out = node_decide(_state(ocr=_ocr(0.05)))
    assert out["decision"] is Decision.REVIEW


def test_confidence_is_a_blend_of_all_three_signals():
    out = node_decide(_state())
    # 0.5 * authenticity + 0.3 * read quality + 0.2 * completeness, all high
    assert 0.7 <= out["confidence"] <= 1.0


def test_review_routes_to_human_and_accept_ends():
    assert route_after_decide({"needs_human_review": True}) == "review"
    assert route_after_decide({"needs_human_review": False}) == "done"


# ------------------------------------------------------------ engine routing

def test_latin_never_routes_to_a_metered_engine():
    decision = route(Script.LATIN)
    assert not decision.provider.metered
    assert not decision.degraded


def test_arabic_without_a_vlm_key_is_marked_degraded():
    """The point of the flag: a Latin model on an Urdu page must not look fine."""
    from docai.config import capabilities

    decision = route(Script.ARABIC)
    if not (capabilities().vlm_gemini or capabilities().vlm_openai):
        assert decision.degraded
        assert "last resort" in decision.reason


# --------------------------------------------------------------- end to end

@pytest.mark.slow
def test_end_to_end_on_a_generated_invoice(tmp_path):
    """A whole pass over a page whose ground truth we control."""
    from docai.data.degrade import apply_profile
    from docai.data.layouts import invoice_classic
    from docai.data.records import invoice_record
    from docai.graph import process

    rng = random.Random(2024)
    record = invoice_record(rng, "latin")
    canvas = invoice_classic(record, rng)
    image, _meta = apply_profile(canvas.img, "clean", rng)
    path = tmp_path / "invoice.jpg"
    image.save(path, quality=95)

    result = process(path, prefer_llm=False)

    assert result.doc_type is DocType.INVOICE
    assert result.ocr is not None and result.ocr.blocks
    assert result.extraction is not None
    invoice = result.extraction.invoice
    assert invoice is not None
    assert invoice.total == pytest.approx(record["total"], abs=0.02)
    assert invoice.invoice_no == record["invoice_no"]
    # A genuine, internally consistent invoice must raise no arithmetic flag.
    arithmetic = [f for f in result.validation.flags if f.detector == "arithmetic"]
    assert arithmetic == [], [f.message for f in arithmetic]
    assert [t.agent for t in result.trace][:4] == ["ingestion", "ocr", "extraction", "validation"]


@pytest.mark.slow
@pytest.mark.skipif(not (CORPUS / "manifest.jsonl").exists(), reason="corpus not built")
def test_tampered_corpus_invoice_is_flagged_with_a_reason():
    """An arithmetic tamper must be caught, and must explain itself."""
    import json

    from docai.graph import process

    rows = [json.loads(x) for x in
            (CORPUS / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    target = next(r for r in rows
                  if r["tamper"]["kind"] in ("edit_line_amount", "inflate_total")
                  and r["script"] == "latin")

    result = process(CORPUS / target["image"], prefer_llm=False)
    assert result.decision is not Decision.ACCEPT
    assert any(f.detector == "arithmetic" for f in result.validation.flags)
    assert all(f.message for f in result.validation.flags)


# ------------------------------------------------------- metered kill-switch

def _fresh_settings(monkeypatch, **env):
    """Settings and capabilities are cached; clear them to read new env vars."""
    from docai import config

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config.settings.cache_clear()
    config.capabilities.cache_clear()
    return config


def test_disable_metered_switches_off_paid_providers(monkeypatch):
    """A key can be present and still cost nothing.

    Deleting a key to avoid spend means putting it back later; this makes
    "that run made no paid call" a one-line guarantee instead of an audit.
    """
    from docai.llm.providers import GeminiProvider, GroqProvider
    from docai.ocr.vlm import GeminiVLMProvider, OpenAIVLMProvider

    config = _fresh_settings(
        monkeypatch,
        GEMINI_API_KEY="test-key",
        GROQ_API_KEY="test-key",
        OPENAI_API_KEY="test-key",
        DOCAI_DISABLE_METERED="1",
    )
    try:
        assert not GeminiVLMProvider.available()
        assert not OpenAIVLMProvider.available()
        assert not GroqProvider.available()
        assert not GeminiProvider.available()

        caps = config.capabilities()
        assert not caps.vlm_gemini and not caps.llm_groq
        assert any("DOCAI_DISABLE_METERED" in n for n in caps.notes)

        # Arabic must still route somewhere, and must be marked degraded so the
        # orchestrator refuses to auto-accept it.
        decision = route(Script.ARABIC)
        assert not decision.provider.metered
        assert decision.degraded
    finally:
        config.settings.cache_clear()
        config.capabilities.cache_clear()


def test_metered_providers_available_when_switch_is_off(monkeypatch):
    from docai.ocr.vlm import GeminiVLMProvider

    config = _fresh_settings(monkeypatch, GEMINI_API_KEY="test-key",
                             DOCAI_DISABLE_METERED="0")
    try:
        assert GeminiVLMProvider.available()
    finally:
        config.settings.cache_clear()
        config.capabilities.cache_clear()


# --------------------------------------------------- script routing by evidence

def test_urdu_page_is_not_silently_accepted_without_a_vision_model(monkeypatch):
    """The regression that motivated the cheap-first design.

    The pre-OCR geometry detector answered "latin" for every Urdu page, so the
    router sent them to a Latin engine, which returned confident nonsense that
    the orchestrator then accepted. Whatever else happens with no vision model
    configured, an Urdu page must end up marked degraded - never accepted.
    """
    import json

    from docai import config
    from docai.agents import ocr as ocr_agent
    from docai.agents.ingestion import preprocess

    monkeypatch.setenv("DOCAI_DISABLE_METERED", "1")
    config.settings.cache_clear()
    config.capabilities.cache_clear()
    try:
        rows = [json.loads(x) for x in
                (CORPUS / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()]
        target = next(r for r in rows if r["script"] == "arabic")
        image, _prov = preprocess(CORPUS / target["image"])

        outcome = ocr_agent.run(image)
        assert outcome.route.degraded, (
            f"Urdu page accepted as a clean read: script={outcome.script}, "
            f"explained={outcome.explained:.2f}"
        )
        assert not outcome.escalated          # nothing metered is available
        assert outcome.explained < 0.75       # most of the page went unread
    finally:
        config.settings.cache_clear()
        config.capabilities.cache_clear()


def test_english_page_is_explained_and_never_escalates(monkeypatch):
    """A normal Latin page must not trip the escalation rule - that costs money."""
    import json

    from docai.agents import ocr as ocr_agent
    from docai.agents.ingestion import preprocess

    rows = [json.loads(x) for x in
            (CORPUS / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    target = next(r for r in rows
                  if r["script"] == "latin" and r["capture"]["profile"] in ("clean", "scan"))
    image, _prov = preprocess(CORPUS / target["image"])

    outcome = ocr_agent.run(image)
    assert outcome.script is Script.LATIN
    assert not outcome.route.degraded
    assert not outcome.escalated
