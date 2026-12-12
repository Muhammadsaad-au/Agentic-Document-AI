"""Runtime configuration and capability detection.

The pipeline is designed to degrade gracefully: every external dependency
(Tesseract binary, VLM API key, LLM API key) is optional, and the system
reports what it actually has rather than pretending. `capabilities()` is the
single source of truth used by the provider registries, the API `/health`
endpoint and the eval harness.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
CORPUS = ROOT / "corpus"
RESULTS = ROOT / "results"


def _load_dotenv() -> None:
    """Minimal .env loader so we don't take a dependency for six lines."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _env(name: str, default: str = "") -> Any:
    """Read an environment variable when Settings is *instantiated*.

    A plain `x: str = os.getenv(...)` default is evaluated once, when the class
    body runs at import time, so nothing set afterwards is ever seen - clearing
    the settings cache re-reads the same frozen defaults. Using a factory makes
    the value genuinely late-bound, which is what lets tests and one-off
    invocations override configuration.
    """
    return field(default_factory=lambda: os.getenv(name, default))


def _env_flag(name: str, default: str = "0") -> Any:
    return field(
        default_factory=lambda: os.getenv(name, default).strip().lower()
        in ("1", "true", "yes", "on")
    )


def _env_num(name: str, default: str, cast) -> Any:
    return field(default_factory=lambda: cast(os.getenv(name, default)))


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = _env("GROQ_API_KEY")
    gemini_api_key: str = _env("GEMINI_API_KEY")
    openai_api_key: str = _env("OPENAI_API_KEY")

    groq_model: str = _env("GROQ_MODEL", "llama-3.3-70b-versatile")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-2.5-flash")
    # Pinned to the model actually measured on this corpus. Two notes:
    # the previous default "gemini-2.5-pro" is retired for new API keys and
    # now 404s (the /models listing still advertises it, so only a real call
    # reveals it); and the "gemini-flash-latest" alias exhausted free-tier
    # quota far faster in testing. Override with GEMINI_VISION_MODEL.
    gemini_vision_model: str = _env("GEMINI_VISION_MODEL", "gemini-3.5-flash")

    # Orchestration policy
    confidence_threshold: float = _env_num("DOCAI_CONFIDENCE_THRESHOLD", "0.70", float)
    ocr_retry_threshold: float = _env_num("DOCAI_OCR_RETRY_THRESHOLD", "0.55", float)
    max_retries: int = _env_num("DOCAI_MAX_RETRIES", "2", int)

    # Ingestion
    target_dpi_long_edge: int = _env_num("DOCAI_TARGET_LONG_EDGE", "1600", int)
    max_deskew_deg: float = _env_num("DOCAI_MAX_DESKEW_DEG", "12.0", float)

    force_ocr_engine: str = _env("DOCAI_OCR_ENGINE")      # "" = auto-route
    force_llm_provider: str = _env("DOCAI_LLM_PROVIDER")  # "" = auto

    #: Hard off-switch for every metered provider, keeping the key in place.
    #: Cheaper than deleting a key you will want back, and it makes "prove this
    #: run cost nothing" a one-line claim rather than an audit.
    disable_metered: bool = _env_flag("DOCAI_DISABLE_METERED")

    #: Transcription is not a reasoning task. Extended thinking dominated
    #: vision latency on the 2.5+ flash models, so it is off by default.
    #: Set DOCAI_VLM_THINKING=1 to allow it back.
    vlm_disable_thinking: bool = field(
        default_factory=lambda: os.getenv("DOCAI_VLM_THINKING", "0").strip().lower()
        not in ("1", "true", "yes", "on")
    )


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings()


@dataclass(frozen=True)
class Capabilities:
    rapidocr: bool = False
    tesseract: bool = False
    vlm_gemini: bool = False
    vlm_openai: bool = False
    llm_groq: bool = False
    llm_gemini: bool = False
    arabic_shaping: bool = False
    raqm: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "ocr": {
                "rapidocr": self.rapidocr,
                "tesseract": self.tesseract,
                "vlm_gemini": self.vlm_gemini,
                "vlm_openai": self.vlm_openai,
            },
            "llm": {"groq": self.llm_groq, "gemini": self.llm_gemini},
            "rendering": {"arabic_shaping": self.arabic_shaping, "raqm_nastaliq": self.raqm},
            "notes": list(self.notes),
        }


@lru_cache(maxsize=1)
def capabilities() -> Capabilities:
    s = settings()
    notes: list[str] = []

    raqm = False
    try:
        from PIL import features  # noqa: PLC0415

        raqm = bool(features.check("raqm"))
    except Exception:  # pragma: no cover - Pillow always present in practice
        pass
    if not raqm:
        notes.append(
            "Pillow built without Raqm/HarfBuzz: Nastaliq cannot be shaped. "
            "Synthetic Urdu corpus is rendered in Naskh (see docs/adr/0003-urdu-naskh-fallback.md)."
        )

    tess = shutil.which("tesseract") is not None and _has_module("pytesseract")
    if not tess:
        notes.append("Tesseract binary not on PATH: classic-OCR baseline falls back to RapidOCR.")

    if not (s.groq_api_key or s.gemini_api_key):
        notes.append("No LLM API key set: extraction runs on the deterministic layout parser.")
    if not (s.gemini_api_key or s.openai_api_key):
        notes.append("No VLM API key set: Tier-2 Urdu VLM rows will be reported as unavailable.")

    if s.disable_metered:
        notes.append(
            "DOCAI_DISABLE_METERED is set: every metered provider is switched off "
            "and this run cannot make a paid API call."
        )

    metered_ok = not s.disable_metered
    return Capabilities(
        rapidocr=_has_module("rapidocr_onnxruntime"),
        tesseract=tess,
        vlm_gemini=bool(s.gemini_api_key) and metered_ok,
        vlm_openai=bool(s.openai_api_key) and metered_ok,
        llm_groq=bool(s.groq_api_key) and metered_ok,
        llm_gemini=bool(s.gemini_api_key) and metered_ok,
        arabic_shaping=_has_module("arabic_reshaper") and _has_module("bidi"),
        raqm=raqm,
        notes=tuple(notes),
    )
