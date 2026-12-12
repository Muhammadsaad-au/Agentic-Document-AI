"""Ingestion agent - get the pixels into a state the OCR engine can use.

Order matters here. Deskew runs first and matters most: on a 2.5 degree skew
the right-hand cells of a table row sit ~45px below the left-hand ones across a
1000px page, which is enough to split one logical row into two and scramble
every column-based extraction downstream.

Upscaling small captures is the second-biggest win. Recognition models have a
minimum text height they were trained around; a 700px-wide fax lands under it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from docai.config import settings
from docai.forensics.metadata import inspect
from docai.schemas import Provenance


def load(path: str | Path) -> np.ndarray:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def _projection_score(binary: np.ndarray, angle: float) -> float:
    """How sharply the ink separates into horizontal bands at this angle.

    When a page is level, every text line concentrates its ink into a few rows,
    so the row-sum profile is spiky and its squared gradient is large. Tilt the
    page and the lines smear across rows, flattening the profile.
    """
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    profile = rotated.sum(axis=1, dtype=np.float64)
    return float(np.square(np.diff(profile)).sum())


def estimate_skew(image: np.ndarray, max_deg: float = 12.0) -> float:
    """Skew angle in degrees, by projection-profile search.

    An earlier version dilated words into lines and averaged the angles of
    their bounding rectangles. It sized the dilation kernel from the page
    width, so on a narrow receipt the kernel was ~10px, never bridged the word
    gaps, and reported 0.00 on visibly tilted pages. Projection profiling has
    no such geometry assumption - it only needs ink.

    Searched coarsely then refined, on a downscaled copy: the score surface is
    smooth and unimodal within a few degrees of level, and the small image
    keeps the whole sweep to a few milliseconds.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = min(1.0, 800.0 / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    if binary.sum() < 255 * 200:
        return 0.0                       # essentially blank; nothing to align

    coarse = np.arange(-max_deg, max_deg + 0.5, 0.5)
    best = max(coarse, key=lambda a: _projection_score(binary, float(a)))
    fine = np.arange(best - 0.5, best + 0.55, 0.1)
    best = max(fine, key=lambda a: _projection_score(binary, float(a)))
    return round(float(best), 2)


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.12:
        return image
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(image, m, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def normalise_contrast(image: np.ndarray) -> np.ndarray:
    """CLAHE on luminance only - keeps colour bands from shifting hue."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_chan, b_chan = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def denoise(image: np.ndarray) -> np.ndarray:
    """Edge-preserving. A plain blur here costs more CER than the noise does."""
    return cv2.bilateralFilter(image, d=5, sigmaColor=45, sigmaSpace=45)


def upscale(image: np.ndarray, target_long_edge: int) -> tuple[np.ndarray, bool]:
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge >= target_long_edge:
        return image, False
    scale = min(2.5, target_long_edge / long_edge)
    out = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    # Mild unsharp mask: interpolation softens stroke edges, and the
    # recognition head is sensitive to that.
    blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.4, blurred, -0.4, 0), True


def preprocess(
    path: str | Path,
    *,
    do_denoise: bool = True,
    do_contrast: bool = True,
) -> tuple[np.ndarray, Provenance]:
    path = Path(path)
    raw = load(path)
    meta = inspect(path)

    prov = Provenance(
        source_path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        width=raw.shape[1],
        height=raw.shape[0],
        exif_present=meta.exif_present,
    )

    angle = estimate_skew(raw, settings().max_deskew_deg)
    image = deskew(raw, angle)
    prov.deskew_deg = round(angle, 3)
    if abs(angle) >= 0.12:
        prov.operations.append(f"deskew({angle:+.2f} deg)")

    if do_denoise:
        image = denoise(image)
        prov.operations.append("bilateral-denoise")
    if do_contrast:
        image = normalise_contrast(image)
        prov.operations.append("clahe")

    image, was_upscaled = upscale(image, settings().target_dpi_long_edge)
    prov.upscaled = was_upscaled
    if was_upscaled:
        prov.operations.append(f"upscale->{max(image.shape[:2])}px + unsharp")

    return image, prov
