"""LLM structured-output extraction.

Optional by design. When a key is configured the extraction agent asks a model
to fill the same pydantic schema the layout parser fills, and the eval harness
can then report both side by side on identical inputs. When no key is
configured the layout parser carries the pipeline and the LLM rows are marked
unavailable rather than estimated.

The prompt is deliberately strict about two things: never invent a value, and
copy digits exactly. An extractor that silently "corrects" 8,914.00 to a value
that makes the arithmetic work would destroy the forgery signal the validation
agent depends on.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from docai.config import settings
from docai.schemas import DocType

SYSTEM_PROMPT = (
    "You extract structured data from OCR text of business documents. "
    "Return ONLY a JSON object matching the requested schema.\n"
    "Rules:\n"
    "1. Copy values exactly as they appear. Never recompute, correct, or reconcile them.\n"
    "2. If a total does not equal subtotal plus tax, report what is printed. "
    "Detecting that mismatch is someone else's job and depends on you not fixing it.\n"
    "3. Use null for anything not present. Never guess.\n"
    "4. Dates as YYYY-MM-DD when unambiguous, otherwise copy verbatim.\n"
    "5. Numbers as JSON numbers without currency symbols or thousands separators."
)

_SCHEMAS: dict[DocType, str] = {
    DocType.INVOICE: """{
  "invoice_no": string|null, "issue_date": string|null, "due_date": string|null,
  "vendor_name": string|null, "buyer_name": string|null, "currency": string|null,
  "line_items": [{"description": string|null, "quantity": number|null,
                  "unit_price": number|null, "amount": number|null}],
  "subtotal": number|null, "tax": number|null, "total": number|null, "tax_id": string|null
}""",
    DocType.ID_CARD: """{
  "full_name": string|null, "father_name": string|null, "id_number": string|null,
  "date_of_birth": string|null, "issue_date": string|null, "expiry_date": string|null,
  "gender": string|null
}""",
    DocType.FORM: """{"pairs": {"<label>": "<value>"}}""",
}


def build_prompt(text: str, doc_type: DocType) -> str:
    schema = _SCHEMAS.get(doc_type, _SCHEMAS[DocType.INVOICE])
    return (
        f"Document type: {doc_type.value}\n\nTarget schema:\n{schema}\n\n"
        f"OCR text:\n---\n{text[:12000]}\n---\n\nJSON:"
    )


def parse_json_response(raw: str) -> dict:
    """Models wrap JSON in prose or fences more often than they should."""
    raw = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", raw, re.S)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw[start:start + end - start + 1])
    raise ValueError(f"no JSON object in model response: {raw[:200]!r}")


class LLMProvider(ABC):
    name = "abstract"

    @classmethod
    @abstractmethod
    def available(cls) -> bool:
        ...

    @abstractmethod
    def complete(self, prompt: str) -> str:
        ...

    def extract_json(self, text: str, doc_type: DocType) -> dict:
        return parse_json_response(self.complete(build_prompt(text, doc_type)))


class GroqProvider(LLMProvider):
    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings().groq_model
        self.name = f"groq:{self.model}"

    @classmethod
    def available(cls) -> bool:
        return bool(settings().groq_api_key) and not settings().disable_metered

    def complete(self, prompt: str) -> str:
        import httpx

        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings().groq_api_key}"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class GeminiProvider(LLMProvider):
    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings().gemini_model
        self.name = f"gemini:{self.model}"

    @classmethod
    def available(cls) -> bool:
        return bool(settings().gemini_api_key) and not settings().disable_metered

    def complete(self, prompt: str) -> str:
        import httpx

        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent",
            headers={"x-goog-api-key": settings().gemini_api_key},
            json={
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0,
                                     "responseMimeType": "application/json"},
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def select() -> LLMProvider | None:
    forced = settings().force_llm_provider
    registry = {"groq": GroqProvider, "gemini": GeminiProvider}
    if forced:
        cls = registry.get(forced)
        if cls is None:
            raise KeyError(f"unknown LLM provider {forced!r}")
        return cls() if cls.available() else None
    for cls in (GroqProvider, GeminiProvider):
        if cls.available():
            return cls()
    return None
