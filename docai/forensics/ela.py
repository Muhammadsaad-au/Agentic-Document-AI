"""Error Level Analysis.

Re-encode the image at a known quality and look at how much each region moves.
A region that was pasted in after the original encode, or re-saved at a
different quality, has a different quantisation history and so a different
error level from its surroundings.

Two things worth being honest about, both of which shape how the rule engine
weights this signal:

1. ELA is a *hint*, not proof. Sharp edges, saturated colour and flat paper all
   produce error-level structure with no tampering involved.
2. Global degradation (our `photo` and `fax` capture profiles) raises the noise
   floor and washes ELA out. The detector therefore reports a contrast measure
   against the page's own statistics rather than an absolute threshold.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class ELAResult:
    peak_ratio: float                     # hottest block vs. page median
    hot_fraction: float                   # share of blocks above the outlier cut
    regions: list[tuple[int, int, int, int]]
    heatmap: np.ndarray | None = None

    @property
    def suspicious(self) -> bool:
        return self.peak_ratio >= 3.0 and self.hot_fraction < 0.12


def _reencode(image: np.ndarray, quality: int) -> np.ndarray:
    pil = Image.fromarray(image[:, :, ::-1] if image.ndim == 3 else image)
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"))
    return out[:, :, ::-1]


def error_level(image: np.ndarray, quality: int = 88) -> np.ndarray:
    recoded = _reencode(image, quality)
    diff = cv2.absdiff(image.astype(np.int16), recoded.astype(np.int16))
    return diff.max(axis=2).astype(np.float32)


def analyse(
    image: np.ndarray,
    quality: int = 88,
    block: int = 32,
    outlier_z: float = 4.0,
    max_regions: int = 6,
) -> ELAResult:
    err = error_level(image, quality)
    h, w = err.shape
    bh, bw = max(1, h // block), max(1, w // block)

    # Block-mean energy, computed by resize for speed - INTER_AREA is a box filter.
    grid = cv2.resize(err, (bw, bh), interpolation=cv2.INTER_AREA)

    # Text edges dominate raw ELA, so normalise each block by how much ink it
    # holds. Otherwise every heading looks like a splice.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    edge_grid = cv2.resize(np.abs(edges), (bw, bh), interpolation=cv2.INTER_AREA)
    norm = grid / (edge_grid + 6.0)

    # Ignore the outermost ring of blocks. Page edges and the partial blocks at
    # the image border produce re-encoding artefacts that have nothing to do
    # with tampering, and they were enough to make clean pages look spliced.
    interior = np.zeros_like(norm, dtype=bool)
    if bh > 2 and bw > 2:
        interior[1:-1, 1:-1] = True
    else:
        interior[:] = True

    values = norm[interior]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, 0.1 * median, 1e-6)

    # Deviation in *either* direction. A region pasted in from a lower-quality
    # source has already lost its high frequencies, so re-encoding changes it
    # less than its surroundings and its error level comes out anomalously
    # LOW. Looking only for high outliers made the detector blind to exactly
    # the splice-and-recompress attack it is meant to catch.
    z = np.abs(norm - median) / scale
    z[~interior] = 0.0

    inside = norm[interior]
    peak_ratio = float(max(inside.max() / (median + 1e-6),
                           (median + 1e-6) / (inside.min() + 1e-6)))
    hot = (z > outlier_z) & interior
    hot_fraction = float(hot[interior].mean())

    regions: list[tuple[int, int, int, int]] = []
    if hot.any():
        mask = (hot.astype(np.uint8) * 255)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scale_x, scale_y = w / bw, h / bh
        boxed = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            boxed.append((area, (int(x * scale_x), int(y * scale_y),
                                 int((x + cw) * scale_x), int((y + ch) * scale_y))))
        boxed.sort(reverse=True, key=lambda t: t[0])
        regions = [b for _a, b in boxed[:max_regions]]

    return ELAResult(peak_ratio=peak_ratio, hot_fraction=hot_fraction,
                     regions=regions, heatmap=norm)


def heatmap_png(image: np.ndarray, quality: int = 88) -> np.ndarray:
    """Colourised ELA for the demo UI. Presentation only."""
    err = error_level(image, quality)
    norm = cv2.normalize(err, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
