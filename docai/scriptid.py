"""Script identification.

The OCR router has a chicken-and-egg problem: it must pick an engine by script,
but script is usually read off the text the engine produces. We break it two
ways.

`detect_from_text` is the cheap, accurate path once any text exists.
`detect_from_image` is a pre-OCR estimate from connected-component geometry:
Arabic-script text is strongly cursive, so its components are wider and far
fewer per unit of ink than Latin, which breaks into discrete letters. It is a
coarse signal and is only used to decide whether spending a metered VLM call is
worth it - never to label output.
"""
from __future__ import annotations

import unicodedata

import cv2
import numpy as np

from docai.schemas import Script

__all__ = ["Script", "detect_from_text", "detect_from_image", "script_ratios", "is_arabic_char"]

_ARABIC_RANGES = (
    (0x0600, 0x06FF),   # Arabic
    (0x0750, 0x077F),   # Arabic Supplement
    (0x08A0, 0x08FF),   # Arabic Extended-A
    (0xFB50, 0xFDFF),   # Presentation Forms-A
    (0xFE70, 0xFEFF),   # Presentation Forms-B
)


def is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _ARABIC_RANGES)


def script_ratios(text: str) -> dict[str, float]:
    arabic = latin = other = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if is_arabic_char(ch):
            arabic += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            latin += 1
        else:
            other += 1
    total = arabic + latin + other
    if total == 0:
        return {"arabic": 0.0, "latin": 0.0, "other": 0.0, "letters": 0}
    return {
        "arabic": arabic / total,
        "latin": latin / total,
        "other": other / total,
        "letters": total,
    }


def detect_from_text(text: str, minority_floor: float = 0.15) -> tuple[Script, float]:
    r = script_ratios(text)
    if r["letters"] < 8:
        return Script.UNKNOWN, 0.0
    a, latin = r["arabic"], r["latin"]
    if a >= minority_floor and latin >= minority_floor:
        return Script.MIXED, min(a, latin) * 2
    if a > latin:
        return Script.ARABIC, a
    if latin > 0:
        return Script.LATIN, latin
    return Script.UNKNOWN, 0.0


def detect_from_image(image: np.ndarray) -> tuple[Script, float]:
    """Pre-OCR guess from ink geometry.

    **Measured at chance on this corpus and no longer used for routing.**
    Over 12 Urdu and 12 Latin pages it answered "latin" every single time:
    adaptive thresholding fragments Naskh ligatures instead of joining them,
    so the "cursive components are wider" premise does not hold, and both
    page families carry plenty of Latin digits. Retained only because the
    negative result is worth keeping visible.

    The OCR agent now reads with the cheap engine first and escalates when
    the page is left unexplained - see docai/agents/ocr.py.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    )
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
    aspects, areas = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < 6 or area < 20 or h > gray.shape[0] * 0.25:
            continue
        aspects.append(w / max(1, h))
        areas.append(area)
    if len(aspects) < 25:
        return Script.UNKNOWN, 0.0

    aspects = np.asarray(aspects)
    # Cursive scripts join letters into long ligature runs; discrete alphabets
    # do not. The fraction of very wide components separates them reasonably.
    wide_frac = float((aspects > 2.2).mean())
    median_aspect = float(np.median(aspects))

    if wide_frac > 0.30 and median_aspect > 1.15:
        return Script.ARABIC, min(1.0, wide_frac * 1.6)
    if wide_frac < 0.18:
        return Script.LATIN, min(1.0, (0.18 - wide_frac) * 4 + 0.4)
    return Script.UNKNOWN, 0.3
