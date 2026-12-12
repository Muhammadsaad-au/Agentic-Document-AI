"""Forensic detectors.

These test the properties that matter operationally: the detectors must stay
*quiet* on clean pages (a detector that fires on everything is worthless even
if its recall is 100%) and must respond to the specific manipulation they claim
to find.
"""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from docai.forensics import copymove, ela, noise

_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def clean_page(width: int = 640, height: int = 480, seed: int = 0) -> np.ndarray:
    """Off-white paper carrying rendered text with no repeated token anywhere.

    Two earlier fixtures were wrong in opposite directions. The first drew
    identical rectangular bars, which is pathological for any descriptor-based
    detector - every bar matches every other, so the ratio test discards them
    all. The second used a small word list, so words genuinely recurred across
    lines and the copy-move detector was right to report duplicated regions.

    "Clean" for a duplicate detector has to mean *nothing on the page is
    duplicated*, so every token here is a distinct random string. Copy-move's
    behaviour on realistic pages that do contain repeated words is measured on
    the corpus instead, and reported in results/RESULTS.md.
    """
    from PIL import Image as PILImage
    from PIL import ImageDraw

    from docai.data.render import font, latin_families

    rng = np.random.default_rng(seed)
    reg, _bold = latin_families()[0]
    face = font(reg, 19)

    page = PILImage.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(page)
    seen: set[str] = set()
    for row in range(50, height - 40, 34):
        tokens = []
        while len(tokens) < 4:
            token = "".join(rng.choice(list(_ALPHABET), size=int(rng.integers(6, 10))))
            if token not in seen:
                seen.add(token)
                tokens.append(token)
        draw.text((36, row), " ".join(tokens), font=face, fill=(28, 28, 32))

    arr = np.asarray(page).astype(np.float32)
    arr = np.clip(arr + rng.normal(0, 3.0, arr.shape), 0, 255)
    return arr.astype(np.uint8)


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


# ----------------------------------------------------------------- quiet-ness

def test_ela_is_quiet_on_a_clean_page():
    assert not ela.analyse(jpeg(clean_page(), 90)).suspicious


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_noise_detector_only_calls_localised_anomalies_suspicious(seed):
    """The one invariant this detector genuinely holds to.

    Its absolute z-scores are not stable - the MAD denominator collapses on
    uniform paper and explodes on textured captures, which is why the flag is
    advisory. What must remain true is the localisation guard: a tamper is a
    small part of a page, so if a large share of the page reads as anomalous,
    the statistic is measuring the capture and the detector must stay silent.
    """
    result = noise.analyse(jpeg(clean_page(seed=seed), 88))
    if result.suspicious:
        assert result.hot_fraction < 0.10, (
            f"called a page-wide anomaly suspicious: hot_fraction={result.hot_fraction}"
        )


def test_noise_flag_is_advisory_and_cannot_hold_a_document():
    """Recorded, but it does not vote.

    On the corpus this signal separated tampered from genuine pages at about
    0.52 precision - chance level - because global capture degradation swamps
    the local noise differences an edit leaves. It is kept as a measurement,
    not as evidence.
    """
    from docai.rules import engine
    from docai.schemas import Decision, Flag, Severity

    flag = Flag(code="noise_inconsistency", severity=Severity.INFO,
                weight=0.0, detector="forensic", message="")
    verdict = engine.summarise([flag], ["noise_residual"])
    assert verdict.authenticity_score == 1.0
    assert verdict.decision is Decision.ACCEPT
    assert "noise_inconsistency" in engine.ADVISORY


def test_copy_move_is_quiet_on_a_clean_page():
    assert not copymove.detect(jpeg(clean_page(), 92)).suspicious


def test_copy_move_ignores_blank_regions():
    """A mostly-blank page is full of identical blocks; none of them is evidence."""
    blank = np.full((400, 400, 3), 250, dtype=np.uint8)
    assert not copymove.detect(blank).suspicious


# ------------------------------------------------------------- responsiveness

def test_copy_move_finds_a_cloned_block():
    page = clean_page(seed=7)
    patch = page[80:150, 60:260].copy()
    page[300:370, 340:540] = patch
    assert copymove.detect(jpeg(page, 95)).suspicious


def test_ela_responds_to_a_locally_recompressed_splice():
    page = jpeg(clean_page(seed=11), 95)
    spliced = page.copy()
    region = spliced[200:280, 150:400]
    spliced[200:280, 150:400] = jpeg(region, 25)
    result = ela.analyse(spliced)
    baseline = ela.analyse(page)
    assert result.peak_ratio > baseline.peak_ratio


def test_ela_heatmap_shape_matches_input():
    page = jpeg(clean_page(), 90)
    assert ela.heatmap_png(page).shape == page.shape


def test_detectors_do_not_crash_on_tiny_or_flat_input():
    tiny = np.full((12, 12, 3), 200, dtype=np.uint8)
    assert not copymove.detect(tiny).suspicious
    assert noise.analyse(tiny).peak_z == 0.0
    ela.analyse(tiny)          # must not raise
