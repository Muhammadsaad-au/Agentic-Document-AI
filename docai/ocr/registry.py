"""Engine registry and routing policy.

Routing is the interesting decision in this project, so it lives in one small
readable function rather than being spread across the agent.

Policy
------
Latin  -> cheapest capable local engine. There is no accuracy case for paying
          for a VLM on Latin invoices.
Arabic -> VLM first when one is configured, because classic recognisers do not
          read Nastaliq (ADR-0001). If none is configured we fall back to a
          local engine *and mark the result low-confidence*, so the orchestrator
          escalates rather than silently emitting garbage.
"""
from __future__ import annotations

from docai.config import settings
from docai.ocr.base import OCRProvider
from docai.ocr.rapid import RapidOCRProvider
from docai.ocr.tesseract import TesseractProvider
from docai.ocr.vlm import GeminiVLMProvider, OpenAIVLMProvider
from docai.schemas import Script

#: Every engine the project knows about, in preference order within a script.
ALL_PROVIDERS: dict[str, type[OCRProvider]] = {
    "rapidocr": RapidOCRProvider,
    "tesseract": TesseractProvider,
    "gemini-vlm": GeminiVLMProvider,
    "openai-vlm": OpenAIVLMProvider,
}

_LATIN_ORDER = ("rapidocr", "tesseract")
_ARABIC_ORDER = ("gemini-vlm", "openai-vlm", "tesseract", "rapidocr")


def available_engines() -> dict[str, bool]:
    return {name: cls.available() for name, cls in ALL_PROVIDERS.items()}


def build(name: str, **kwargs) -> OCRProvider:
    cls = ALL_PROVIDERS.get(name)
    if cls is None:
        raise KeyError(f"unknown OCR engine {name!r}; known: {sorted(ALL_PROVIDERS)}")
    if cls is TesseractProvider and "lang" not in kwargs:
        kwargs["lang"] = "eng"
    return cls(**kwargs)


class RouteDecision:
    __slots__ = ("provider", "reason", "degraded")

    def __init__(self, provider: OCRProvider, reason: str, degraded: bool = False) -> None:
        self.provider = provider
        self.reason = reason
        #: True when we ran an engine outside its competence because nothing
        #: better was available. The orchestrator uses this to force review.
        self.degraded = degraded


def route(script: Script) -> RouteDecision:
    forced = settings().force_ocr_engine
    if forced:
        return RouteDecision(build(forced), f"forced by DOCAI_OCR_ENGINE={forced}")

    if script is Script.ARABIC:
        for name in _ARABIC_ORDER:
            cls = ALL_PROVIDERS[name]
            if not cls.available():
                continue
            if name == "tesseract":
                prov = TesseractProvider(lang="urd")
                if "urd" not in prov.languages():
                    continue
                return RouteDecision(prov, "Tesseract with Urdu traineddata (no VLM key set)")
            degraded = name == "rapidocr"
            reason = (
                "VLM-first for Arabic script (ADR-0001)"
                if not degraded
                else "no Urdu-capable engine configured; running Latin model as a last resort"
            )
            return RouteDecision(cls(), reason, degraded=degraded)

    for name in _LATIN_ORDER:
        cls = ALL_PROVIDERS[name]
        if cls.available():
            return RouteDecision(cls(), f"cheapest available local engine for {script.value}")

    raise RuntimeError(
        "No OCR engine available. Install rapidocr-onnxruntime, or put tesseract on PATH."
    )
