"""Tesseract via pytesseract - the classic-OCR baseline.

Only usable when the `tesseract` binary is on PATH. Kept because it is the
reference point the OCR literature reports against, and because it can be
pointed at Urdu traineddata (`-l urd`) for a like-for-like Tier-2 comparison
where the models are installed.
"""
from __future__ import annotations

import shutil

import numpy as np

from docai.ocr.base import OCRProvider
from docai.schemas import OCRResult, Script, TextBlock


class TesseractProvider(OCRProvider):
    name = "tesseract"
    supports = (Script.LATIN, Script.ARABIC)
    metered = False

    def __init__(self, lang: str = "eng") -> None:
        self.lang = lang
        self.name = f"tesseract:{lang}"

    @classmethod
    def available(cls) -> bool:
        if shutil.which("tesseract") is None:
            return False
        try:
            import pytesseract  # noqa: F401

            return True
        except ImportError:
            return False

    def languages(self) -> list[str]:
        import pytesseract

        try:
            return list(pytesseract.get_languages(config=""))
        except Exception:
            return []

    def _run(self, image: np.ndarray) -> OCRResult:
        import pytesseract
        from PIL import Image

        pil = Image.fromarray(image[:, :, ::-1]) if image.ndim == 3 else Image.fromarray(image)
        data = pytesseract.image_to_data(
            pil, lang=self.lang, output_type=pytesseract.Output.DICT
        )
        blocks: list[TextBlock] = []
        for i, text in enumerate(data["text"]):
            text = (text or "").strip()
            conf = float(data["conf"][i])
            if not text or conf < 0:
                continue
            x, y = int(data["left"][i]), int(data["top"][i])
            w, h = int(data["width"][i]), int(data["height"][i])
            blocks.append(
                TextBlock(text=text, confidence=conf / 100.0, box=(x, y, x + w, y + h))
            )
        return OCRResult(engine=self.name, blocks=blocks)
