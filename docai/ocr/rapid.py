"""RapidOCR (PP-OCR models via ONNX Runtime).

The default engine. It matters that this one is pip-installable and runs
offline with no system binary and no API key: it makes every number in
results/ reproducible on a clean checkout, which is the whole point of the
eval harness.

Its detection/recognition models are trained on Latin and Chinese. It is *not*
expected to read Urdu, and the Tier-2 benchmark reports exactly that rather
than hiding it.
"""
from __future__ import annotations

import threading

import numpy as np

from docai.ocr.base import OCRProvider
from docai.schemas import OCRResult, Script, TextBlock

_engine = None
_lock = threading.Lock()


def _get_engine():
    """Load once and share. Model init is ~1.5s and is not thread-safe."""
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                from rapidocr_onnxruntime import RapidOCR

                _engine = RapidOCR()
    return _engine


class RapidOCRProvider(OCRProvider):
    name = "rapidocr"
    supports = (Script.LATIN,)
    metered = False

    @classmethod
    def available(cls) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401

            return True
        except ImportError:
            return False

    def _run(self, image: np.ndarray) -> OCRResult:
        engine = _get_engine()
        with _lock:
            raw, _elapse = engine(image)
        blocks: list[TextBlock] = []
        for entry in raw or []:
            poly, text, conf = entry[0], entry[1], entry[2]
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            blocks.append(
                TextBlock(
                    text=str(text),
                    confidence=float(conf),
                    box=(int(x0), int(y0), int(x1), int(y1)),
                )
            )
        return OCRResult(engine=self.name, blocks=blocks)
