"""Validation / forgery agent.

Runs three independent families of check over the same document and hands the
rule engine a flat list of flags:

  semantic   arithmetic, temporal ordering, published check digits
  forensic   ELA, noise-residual inconsistency, copy-move block matching
  provenance EXIF and quantisation-table signals

Independence is the point. A forger who beats the pixel forensics with a clean
full-page re-encode still has to make the arithmetic add up, and vice versa.
Every flag carries the evidence that produced it, so the output explains
itself.
"""
from __future__ import annotations

import time

import numpy as np

from docai.forensics import copymove, ela, noise
from docai.forensics.metadata import inspect
from docai.rules import consistency, engine
from docai.schemas import (
    DocType,
    Extraction,
    Flag,
    OCRResult,
    Severity,
    Validation,
)


def _semantic_flags(ex: Extraction, ocr_text: str) -> tuple[list[Flag], list[str]]:
    flags: list[Flag] = []
    checks: list[str] = []

    if ex.doc_type is DocType.INVOICE and ex.invoice is not None:
        for rule in consistency.INVOICE_RULES:
            checks.append(rule.__name__)
            flags.extend(rule(ex.invoice))
        checks.append("check_bank_details")
        flags.extend(consistency.check_bank_details(ocr_text))

    elif ex.doc_type is DocType.ID_CARD and ex.id_card is not None:
        for rule in consistency.ID_RULES:
            checks.append(rule.__name__)
            flags.extend(rule(ex.id_card))

    elif ex.doc_type is DocType.FORM and ex.form is not None:
        checks.append("check_form_pairs")
        flags.extend(consistency.check_form_pairs(ex.form.pairs))

    return flags, checks


def _forensic_flags(image: np.ndarray) -> tuple[list[Flag], list[str], dict[str, float]]:
    flags: list[Flag] = []
    checks = ["ela", "noise_residual", "copy_move"]

    e = ela.analyse(image)
    if e.suspicious:
        flags.append(Flag(
            code="ela_outlier",
            severity=Severity.INFO,
            # Advisory, weight zero, on the measurement. Over the Tier-1 corpus
            # this flag fired on 29 tampered and 63 genuine pages: precision
            # 0.315 against a 0.351 base rate, i.e. *below* chance. Letting it
            # vote made the whole system worse. See ADR-0006.
            weight=0.0,
            detector="forensic",
            message=(
                f"A localised region re-compresses {e.peak_ratio:.1f}x differently "
                f"from the rest of the page. Recorded for analysis only: on this "
                f"corpus the signal did not separate tampered from genuine pages, "
                f"and it does not affect the decision."
            ),
            evidence={"peak_ratio": round(e.peak_ratio, 2),
                      "hot_fraction": round(e.hot_fraction, 4),
                      "regions": e.regions[:4]},
        ))

    n = noise.analyse(image)
    if n.suspicious:
        # Advisory only, weight zero, on the evidence. Measured on the corpus,
        # noise-residual inconsistency separated tampered from genuine pages
        # barely better than chance (median z 431 vs 368; no threshold reached
        # better than 0.52 precision). The capture degradation that makes this
        # corpus realistic - camera noise, rescaling, aggressive JPEG - swamps
        # the local noise differences an edit leaves behind. The measurement is
        # still recorded in `metrics` so the claim stays checkable, but it does
        # not get to hold a document. See docs/adr/0004-noise-detector-advisory.md.
        flags.append(Flag(
            code="noise_inconsistency",
            severity=Severity.INFO,
            weight=0.0,
            detector="forensic",
            message=(
                f"Sensor-noise level in one region sits {n.peak_z:.1f} deviations from "
                f"the page median. Recorded for analysis only: this signal showed no "
                f"usable separation on the evaluation corpus and does not affect the "
                f"decision."
            ),
            evidence={"peak_z": round(n.peak_z, 2), "regions": n.regions[:4],
                      "advisory": True},
        ))

    c = copymove.detect(image)
    if c.suspicious:
        flags.append(Flag(
            code="copy_move",
            severity=Severity.INFO,
            # A hand-picked sample suggested 0.71 precision. Over the full
            # Tier-1 corpus it was 0.350 against a 0.351 base rate - exactly
            # uninformative. The sample was not representative, and the full
            # measurement is the one that counts. Advisory. See ADR-0006.
            weight=0.0,
            detector="forensic",
            message=(
                f"{c.matched_blocks} keypoints appear twice at one constant offset "
                f"with the regions matching pixel-for-pixel. Recorded for analysis "
                f"only: documents contain too much legitimately repeated content "
                f"for this to be evidence, and it does not affect the decision."
            ),
            evidence={"matched_blocks": c.matched_blocks, "pairs": c.pairs[:3]},
        ))

    metrics = {
        "ela_peak_ratio": round(e.peak_ratio, 4),
        "ela_hot_fraction": round(e.hot_fraction, 5),
        "noise_peak_z": round(n.peak_z, 4),
        "noise_hot_fraction": round(n.hot_fraction, 5),
        "copymove_blocks": float(c.matched_blocks),
        "copymove_pairs": float(len(c.pairs)),
    }
    return flags, checks, metrics


def _provenance_flags(path: str | None) -> tuple[list[Flag], list[str]]:
    if not path:
        return [], []
    meta = inspect(path)
    flags: list[Flag] = []
    if meta.editor_signature:
        flags.append(Flag(
            code="editor_metadata",
            severity=Severity.MEDIUM,
            weight=0.30,
            detector="rule",
            message=f"File metadata names an image editor ({meta.software}).",
            evidence={"software": meta.software},
        ))
    return flags, ["metadata"]


def run(
    image: np.ndarray,
    extraction: Extraction,
    ocr: OCRResult,
    source_path: str | None = None,
    ocr_confidence_floor: float = 0.55,
) -> Validation:
    start = time.perf_counter()
    flags: list[Flag] = []
    checks: list[str] = []

    semantic_flags, semantic_checks = _semantic_flags(extraction, ocr.text)
    forensic_flags, forensic_checks, metrics = _forensic_flags(image)
    provenance_flags, provenance_checks = _provenance_flags(source_path)

    flags.extend(semantic_flags + forensic_flags + provenance_flags)
    checks.extend(semantic_checks + forensic_checks + provenance_checks)

    # Advisory: poor OCR makes every semantic check less trustworthy, so say so
    # rather than quietly letting a weak read look clean.
    if ocr.blocks and ocr.mean_confidence < ocr_confidence_floor:
        flags.append(Flag(
            code="low_ocr_confidence",
            severity=Severity.INFO,
            weight=0.0,
            detector="rule",
            message=(
                f"Mean OCR confidence {ocr.mean_confidence:.2f} is below "
                f"{ocr_confidence_floor:.2f}; field-level checks are less reliable."
            ),
            evidence={"mean_confidence": round(ocr.mean_confidence, 3)},
        ))

    validation = engine.summarise(flags, checks)
    metrics["ocr_mean_confidence"] = round(ocr.mean_confidence, 4)
    validation.metrics = metrics
    validation.latency_ms = (time.perf_counter() - start) * 1000
    return validation
