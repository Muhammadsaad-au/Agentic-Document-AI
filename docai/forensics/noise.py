"""Local noise-residual inconsistency.

A camera or scanner lays down one noise process across the whole page. Text
that was drawn in afterwards - by an editor, not a sensor - is locally too
clean, and text pasted from another capture is locally too noisy. Either way
the residual variance of that patch sits outside the page's own distribution.

Complements ELA: ELA keys on quantisation history, this keys on sensor noise,
so they fail in different circumstances.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class NoiseResult:
    peak_z: float = 0.0
    hot_fraction: float = 0.0
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def suspicious(self) -> bool:
        # A tamper is *localised*. If a large share of the page is anomalous we
        # are looking at uneven capture, not an edit.
        return self.peak_z >= 6.0 and 0.0 < self.hot_fraction < 0.10


def analyse(image: np.ndarray, block: int = 32, z_cut: float = 5.0,
            max_regions: int = 5) -> NoiseResult:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = gray.astype(np.float32)

    # High-pass residual: what the median filter cannot explain is noise + edges.
    residual = gray - cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)

    h, w = residual.shape
    bh, bw = max(1, h // block), max(1, w // block)
    sq = cv2.resize(residual ** 2, (bw, bh), interpolation=cv2.INTER_AREA)
    mean = cv2.resize(residual, (bw, bh), interpolation=cv2.INTER_AREA)
    var = np.maximum(sq - mean ** 2, 0.0)

    # Ink-heavy blocks carry edge energy, not sensor noise. Suppress them so the
    # comparison is between comparable surfaces.
    ink = cv2.resize((gray < 160).astype(np.float32), (bw, bh), interpolation=cv2.INTER_AREA)
    mask = ink < 0.55
    if mask.sum() < 12:
        return NoiseResult()

    vals = var[mask]
    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median)))

    # On a clean page most blocks are blank paper with almost identical
    # variance, so the MAD collapses towards zero and every mild deviation
    # scores in the hundreds of sigma - the detector then fires on everything.
    # Floor the scale against the page's own signal level so "unusual" stays
    # relative to something real.
    scale = max(1.4826 * mad, 0.25 * median, 0.5)
    z = np.abs(var - median) / scale
    z[~mask] = 0.0

    peak = float(z.max())
    hot_fraction = float((z > z_cut)[mask].mean()) if mask.any() else 0.0
    regions: list[tuple[int, int, int, int]] = []
    hot = (z > z_cut).astype(np.uint8) * 255
    if hot.any():
        hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = w / bw, h / bh
        boxed = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            boxed.append((cw * ch, (int(x * sx), int(y * sy),
                                    int((x + cw) * sx), int((y + ch) * sy))))
        boxed.sort(reverse=True, key=lambda t: t[0])
        regions = [b for _a, b in boxed[:max_regions]]

    return NoiseResult(peak_z=peak, hot_fraction=hot_fraction, regions=regions)
