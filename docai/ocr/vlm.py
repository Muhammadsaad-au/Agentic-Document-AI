"""Vision-LLM OCR providers - the Tier-2 Urdu path.

Rationale for making this the *primary* Urdu engine rather than a fine-tuned
recogniser is recorded in docs/adr/0001-vlm-first-urdu-ocr.md.

These providers are the only metered part of the system. When no key is
configured they report themselves unavailable, the router falls back, and the
eval harness prints the Tier-2 row as `unavailable` instead of inventing a
number.

VLMs return prose, not boxes, so the result is a single full-page block. That
is enough for CER/WER and for the extraction agent, which consumes text.
"""
from __future__ import annotations

import base64
import io
import json
import time

import numpy as np
from PIL import Image

from docai.config import settings
from docai.ocr.base import OCRProvider
from docai.schemas import OCRResult, Script, TextBlock

TRANSCRIBE_PROMPT = (
    "Transcribe every character of text visible in this document image, exactly as "
    "printed. Preserve the original reading order and line breaks. Do not translate, "
    "summarise, correct, reformat, or add commentary. Output the raw text only."
)

_TIMEOUT = 120.0

#: Free-tier vision quota is tight and a burst of page reads trips it, so a
#: rate-limited call is retried rather than recorded as a failed page. Kept
#: short and bounded - the eval harness runs hundreds of these and must not
#: hang on a quota that is exhausted for the day.
_RETRY_STATUSES = (429, 500, 502, 503, 504)
_MAX_ATTEMPTS = 4
_BACKOFF_BASE = 4.0


def _post_with_retry(url: str, *, json: dict, headers: dict):
    """POST with exponential backoff on rate limits and transient server errors.

    Also translates Google's model-retirement 404 into an error a reader can
    act on. `gemini-2.5-pro` was the documented default here until the API
    began answering `404: no longer available to new users` for it - the model
    is still advertised by the /models listing, so nothing surfaces the problem
    except the call itself.
    """
    import httpx

    last: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        response = httpx.post(url, json=json, headers=headers, timeout=_TIMEOUT)
        if response.status_code == 404 and "no longer available" in response.text:
            raise RuntimeError(
                f"model retired by the provider: {response.text[:220]} "
                "Set GEMINI_VISION_MODEL in .env to a current model."
            )
        if response.status_code not in _RETRY_STATUSES:
            response.raise_for_status()
            return response

        # Two different things arrive as 429 and only one of them is worth
        # waiting for. A per-minute throttle clears in seconds. A per-day quota
        # does not clear until the quota resets, so backing off 28 seconds
        # against it just burns wall time before failing anyway - and the free
        # tier rations requests per *day* (20/model), which is the limit a real
        # run actually hits.
        if response.status_code == 429 and _is_daily_quota(response.text):
            raise RuntimeError(
                "daily quota exhausted for this model (free tier allows ~20 "
                "requests per day per model). Switch GEMINI_VISION_MODEL to a "
                "model you have not spent today, or wait for the quota to reset. "
                f"Provider said: {_quota_detail(response.text)}"
            )

        last = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        if attempt < _MAX_ATTEMPTS - 1:
            time.sleep(_BACKOFF_BASE * (2 ** attempt))

    raise RuntimeError(
        f"giving up after {_MAX_ATTEMPTS} attempts: {last}. "
        "If this is a 429, the per-minute rate limit is saturated."
    )


def _is_daily_quota(body: str) -> bool:
    low = body.lower()
    return any(marker in low for marker in ("perday", "per day", "requests_per_day", "/d'"))


def _quota_detail(body: str) -> str:
    """Pull the human-readable line out of a Google error envelope."""
    try:
        import json as _json

        return str(_json.loads(body).get("error", {}).get("message", ""))[:200]
    except Exception:
        return body[:200]


#: Page images go up as JPEG, not PNG. A preprocessed 1600px page is ~1.58 MB
#: as base64 PNG and ~217 KB as base64 JPEG q85 - seven times less to upload on
#: every single metered call. The accuracy cost is close to nil here because the
#: source captures are already JPEG, so this re-encodes rather than introducing
#: a new generation of artefacts.
JPEG_QUALITY = 88


def _image_b64(image: np.ndarray) -> tuple[str, str]:
    """Return (mime_type, base64 payload) for a page image."""
    arr = image[:, :, ::-1] if image.ndim == 3 else image
    buf = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(
        buf, format="JPEG", quality=JPEG_QUALITY, optimize=True
    )
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")


def _whole_page(text: str, engine: str, image: np.ndarray, conf: float) -> OCRResult:
    h, w = image.shape[:2]
    blocks = []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    step = h / max(1, len(lines))
    for i, line in enumerate(lines):
        blocks.append(
            TextBlock(text=line.strip(), confidence=conf,
                      box=(0, int(i * step), w, int((i + 1) * step)))
        )
    return OCRResult(engine=engine, blocks=blocks)


class GeminiVLMProvider(OCRProvider):
    """Gemini vision. Best published Nastaliq accuracy in the LREC-2026 benchmark."""

    name = "gemini-vlm"
    supports = (Script.LATIN, Script.ARABIC)
    metered = True

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings().gemini_vision_model
        self.name = f"gemini-vlm:{self.model}"

    @classmethod
    def available(cls) -> bool:
        return bool(settings().gemini_api_key) and not settings().disable_metered

    def _run(self, image: np.ndarray) -> OCRResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        mime, data = _image_b64(image)
        # Transcription is not a reasoning task, and extended thinking is the
        # single largest contributor to latency on the 2.5+ flash models - a
        # page read that should take seconds was taking ~30. Budget 0 turns it
        # off; older models reject the field, so `_post_with_retry` retries once
        # without it rather than failing the call.
        generation: dict = {"temperature": 0.0}
        if settings().vlm_disable_thinking:
            generation["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {
            "contents": [{
                "parts": [
                    {"text": TRANSCRIBE_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": data}},
                ]
            }],
            "generationConfig": generation,
        }
        headers = {"x-goog-api-key": settings().gemini_api_key}
        try:
            response = _post_with_retry(url, json=payload, headers=headers)
        except Exception as exc:
            # Models that predate the thinking controls reject the field with a
            # 400. Drop it and try once more rather than failing the page.
            if "thinking" not in str(exc).lower() or "thinkingConfig" not in str(payload):
                raise
            payload["generationConfig"].pop("thinkingConfig", None)
            response = _post_with_retry(url, json=payload, headers=headers)

        body = response.json()
        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"unexpected Gemini response: {json.dumps(body)[:400]}") from exc
        # A VLM does not expose token probabilities here; 0.9 is a declared
        # prior, not a measurement, and the router treats it as such.
        return _whole_page(text, self.name, image, conf=0.90)


class OpenAIVLMProvider(OCRProvider):
    name = "openai-vlm"
    supports = (Script.LATIN, Script.ARABIC)
    metered = True

    def __init__(self, model: str = "gpt-4o") -> None:
        self.model = model
        self.name = f"openai-vlm:{model}"

    @classmethod
    def available(cls) -> bool:
        return bool(settings().openai_api_key) and not settings().disable_metered

    def _run(self, image: np.ndarray) -> OCRResult:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": TRANSCRIBE_PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": "data:{};base64,{}".format(*_image_b64(image))}},
                ],
            }],
        }
        r = _post_with_retry(
            "https://api.openai.com/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {settings().openai_api_key}"},
        )
        text = r.json()["choices"][0]["message"]["content"]
        return _whole_page(text, self.name, image, conf=0.90)
