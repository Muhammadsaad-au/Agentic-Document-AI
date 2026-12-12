"""Copy-move detection by keypoint matching with displacement clustering.

Measured over the full Tier-1 corpus: precision **0.350** against a 0.351
tampered base rate - i.e. uninformative. An earlier figure of 0.71 came from
a hand-picked 30-document sample and did not survive the full run; that was
overfitting, and the full-corpus number is the one that counts.

The flag is therefore advisory: it is recorded and drawn in the UI, and it
carries zero weight in the decision. See docs/adr/0006-pixel-forensics-do-not-vote.md.
The implementation below is still the right one for the technique - it is the
technique that does not survive realistically degraded document scans.

An earlier implementation tiled the page on a fixed grid and hashed each tile.
That cannot work in general: a forger pastes at an arbitrary offset, so the
source and destination tiles fall on different phases of the grid and never
produce identical signatures. A clone offset by (280, 220) with a 12px stride
lands 4px out of phase and goes completely undetected.

Keypoint descriptors do not care about grid phase, so that is what we use.

The document-specific problem is the opposite one: pages are full of genuinely
repeated content. The same glyph, the same table rule, the same label appears
dozens of times, and every one of those is a legitimate duplicate. Two guards
handle it:

* matches must agree on a single **displacement vector** - a real cloned region
  moves as one rigid block, whereas repeated glyphs scatter across many
  different offsets;
* the agreeing matches must be **spatially clustered**, not sprinkled over the
  page, since a clone is contiguous.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CopyMoveResult:
    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = field(
        default_factory=list
    )
    matched_blocks: int = 0
    #: Largest number of matches sharing one displacement vector.
    best_cluster: int = 0

    @property
    def suspicious(self) -> bool:
        return len(self.pairs) >= 1


def _detector():
    """SIFT where the build has it, ORB otherwise. Both ship with OpenCV."""
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=3000), "sift"
    return cv2.ORB_create(nfeatures=3000), "orb"


def detect(
    image: np.ndarray,
    min_offset: int = 40,
    ratio: float = 0.62,
    tolerance: int = 6,
    min_cluster: int = 20,
    max_spread_ratio: float = 0.45,
) -> CopyMoveResult:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if min(gray.shape) < 48:
        return CopyMoveResult()

    detector, kind = _detector()
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 2 * min_cluster:
        return CopyMoveResult()

    if kind == "sift":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        descriptors = descriptors.astype(np.float32)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    # Match the image against itself. Neighbour 0 is always the point itself,
    # so the nearest genuine candidate is index 1, and index 2 gives the ratio
    # test something to reject against.
    knn = matcher.knnMatch(descriptors, descriptors, k=3)

    votes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for neighbours in knn:
        if len(neighbours) < 3:
            continue
        _self, first, second = neighbours[:3]
        if second.distance <= 0:
            continue
        if first.distance / second.distance > ratio:
            continue        # ambiguous: this descriptor repeats all over the page

        a, b = first.queryIdx, first.trainIdx
        if a == b:
            continue
        (x0, y0), (x1, y1) = keypoints[a].pt, keypoints[b].pt
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) + abs(dy) < min_offset:
            continue
        # Canonical direction so A->B and B->A vote together.
        if (dx, dy) < (0, 0):
            dx, dy, x0, y0, x1, y1 = -dx, -dy, x1, y1, x0, y0
        key = (int(round(dx / tolerance)), int(round(dy / tolerance)))
        votes.setdefault(key, []).append(
            ((int(x0), int(y0)), (int(x1), int(y1)))
        )

    diagonal = float(np.hypot(*gray.shape))
    pairs: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    matched = 0
    best_cluster = max((len(v) for v in votes.values()), default=0)

    for _key, members in sorted(votes.items(), key=lambda kv: -len(kv[1])):
        if len(members) < min_cluster:
            continue
        src = np.array([m[0] for m in members], dtype=np.float32)
        dst = np.array([m[1] for m in members], dtype=np.float32)
        # A clone is contiguous; matches smeared across the whole page are the
        # signature of a repeated motif, not a paste.
        spread = float(np.hypot(*(src.max(axis=0) - src.min(axis=0))))
        if spread > diagonal * max_spread_ratio:
            continue

        pad = 6
        src_box = (int(src[:, 0].min()) - pad, int(src[:, 1].min()) - pad,
                   int(src[:, 0].max()) + pad, int(src[:, 1].max()) + pad)
        dst_box = (int(dst[:, 0].min()) - pad, int(dst[:, 1].min()) - pad,
                   int(dst[:, 0].max()) + pad, int(dst[:, 1].max()) + pad)

        # Keypoint agreement alone is not enough on documents: the same word
        # printed twice produces matching descriptors at a consistent offset
        # without anything having been cloned. Verify by comparing the two
        # regions pixel for pixel. A genuine paste is near-identical across its
        # whole area; two occurrences of a repeated word differ as soon as you
        # look at the whitespace and neighbours around them.
        if _region_similarity(gray, src_box, dst_box) < 0.92:
            continue
        if _is_periodic(gray, src_box, dst_box):
            continue
        if not _carries_text(gray, src_box):
            continue

        pairs.append((src_box, dst_box))
        matched += len(members)
        if len(pairs) >= 3:
            break

    return CopyMoveResult(pairs=pairs, matched_blocks=matched, best_cluster=best_cluster)


def _is_periodic(
    gray: np.ndarray,
    src: tuple[int, int, int, int],
    dst: tuple[int, int, int, int],
    threshold: float = 0.86,
) -> bool:
    """Is this displacement part of a repeating lattice rather than a clone?

    This is the guard that makes the detector usable on documents. A table
    repeats its row structure at an exact pitch, so hundreds of keypoints agree
    on the displacement "one row down" and the regions really are near
    identical - every test based on similarity alone passes.

    The distinguishing property is *order*: a forger's clone produces exactly
    two copies, whereas periodic structure continues. So we step the same
    displacement once more. If a third copy is also there, we are looking at a
    table, a ruled list, or a repeated column, and we say nothing.
    """
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    h, w = gray.shape
    for step in (2, -1):
        probe = (src[0] + dx * step, src[1] + dy * step,
                 src[2] + dx * step, src[3] + dy * step)
        if probe[0] < 0 or probe[1] < 0 or probe[2] > w or probe[3] > h:
            continue
        if _region_similarity(gray, src, probe) >= threshold:
            return True
    return False


def _carries_text(gray: np.ndarray, box: tuple[int, int, int, int],
                  min_area: int = 1200) -> bool:
    """Reject blank paper and solid fills, which duplicate trivially."""
    x0, y0, x1, y1 = (max(0, box[0]), max(0, box[1]),
                      min(gray.shape[1], box[2]), min(gray.shape[0], box[3]))
    if (x1 - x0) * (y1 - y0) < min_area or (y1 - y0) < 10:
        return False
    patch = gray[y0:y1, x0:x1]
    ink = float((patch < patch.mean() - 18).mean())
    # Real text covers a modest fraction of its bounding box. Near-zero is
    # blank paper; a very high value is a solid block of colour.
    return 0.02 <= ink <= 0.55


def _region_similarity(
    gray: np.ndarray,
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:
    """Normalised cross-correlation between two page regions, 0..1."""
    h, w = gray.shape
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    side_w, side_h = min(aw, bw), min(ah, bh)
    if side_w < 12 or side_h < 8:
        return 0.0

    ax0, ay0 = max(0, a[0]), max(0, a[1])
    bx0, by0 = max(0, b[0]), max(0, b[1])
    side_w = min(side_w, w - ax0, w - bx0)
    side_h = min(side_h, h - ay0, h - by0)
    if side_w < 12 or side_h < 8:
        return 0.0

    pa = gray[ay0:ay0 + side_h, ax0:ax0 + side_w].astype(np.float32)
    pb = gray[by0:by0 + side_h, bx0:bx0 + side_w].astype(np.float32)
    pa -= pa.mean()
    pb -= pb.mean()
    denom = float(np.sqrt((pa ** 2).sum() * (pb ** 2).sum()))
    if denom < 1e-6:
        return 0.0
    return float((pa * pb).sum() / denom)
