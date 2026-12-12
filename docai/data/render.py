"""Rendering primitives shared by the synthetic corpus generators.

Handles the two things that are genuinely fiddly: locating usable fonts on an
arbitrary machine, and laying out right-to-left Urdu text without a HarfBuzz
shaper.
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from docai.config import FONTS, capabilities

_WINDOWS_FONTS = Path("C:/Windows/Fonts")
_LINUX_FONTS = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]

# Latin families, ordered by preference. Each entry: (regular, bold).
_LATIN_CANDIDATES = [
    ("arial.ttf", "arialbd.ttf"),
    ("calibri.ttf", "calibrib.ttf"),
    ("times.ttf", "timesbd.ttf"),
    ("verdana.ttf", "verdanab.ttf"),
    ("tahoma.ttf", "tahomabd.ttf"),
    ("consola.ttf", "consolab.ttf"),
    ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
]

_ARABIC_CANDIDATES = ["NotoNaskhArabic.ttf", "Amiri-Regular.ttf"]


def _search(name: str) -> Path | None:
    p = FONTS / name
    if p.exists():
        return p
    p = _WINDOWS_FONTS / name
    if p.exists():
        return p
    for root in _LINUX_FONTS:
        if root.exists():
            hit = next(root.rglob(name), None)
            if hit:
                return hit
    return None


def latin_families() -> list[tuple[Path, Path]]:
    """Every (regular, bold) Latin font pair actually present on this machine."""
    found = []
    for reg, bold in _LATIN_CANDIDATES:
        r = _search(reg)
        if r is None:
            continue
        b = _search(bold) or r
        found.append((r, b))
    if not found:
        raise RuntimeError("No usable Latin TrueType font found on this system.")
    return found


def arabic_families() -> list[Path]:
    found = [p for p in (_search(n) for n in _ARABIC_CANDIDATES) if p is not None]
    if not found:
        raise RuntimeError(
            "No Arabic-script font found. Run `python -m docai.data.fetch_fonts`."
        )
    return found


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def shape_rtl(text: str) -> str:
    """Convert logical Urdu text to a visually-ordered, glyph-shaped string.

    Pillow here is built without Raqm, so we do the shaping ourselves with
    arabic-reshaper (logical -> Arabic Presentation Forms) and python-bidi
    (logical -> visual order). This produces correct Naskh; Nastaliq needs a
    real HarfBuzz pass and is out of scope (ADR-0003).
    """
    if not capabilities().arabic_shaping:
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display

    return get_display(arabic_reshaper.reshape(text))


def text_size(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.FreeTypeFont) -> tuple[int, int]:
    x0, y0, x1, y1 = draw.textbbox((0, 0), s, font=f)
    return x1 - x0, y1 - y0


def paper(width: int, height: int, rng: random.Random) -> Image.Image:
    """Off-white page with a faint paper tint, so pure-white ELA is not trivial."""
    base = rng.randint(246, 254)
    img = Image.new("RGB", (width, height), (base, base, max(238, base - 3)))
    return img
