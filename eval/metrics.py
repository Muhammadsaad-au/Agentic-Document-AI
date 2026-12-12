"""Metric primitives.

Kept separate from the runners so the definitions are inspectable - what
counts as a correct field, and how text is normalised before comparison, is
where document-AI benchmarks quietly differ from each other.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# ------------------------------------------------------------------- OCR

def cer(reference: str, hypothesis: str) -> float:
    import jiwer

    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.cer(reference, hypothesis))


def wer(reference: str, hypothesis: str) -> float:
    import jiwer

    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0
    return float(jiwer.wer(reference, hypothesis))


def normalise_for_ocr(text: str) -> str:
    """Collapse whitespace and unify Unicode form.

    We do *not* strip punctuation or case: on invoices those carry meaning
    (currency symbols, decimal points, hyphenated document numbers), and
    removing them would flatter the score.
    """
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------- extraction

def normalise_field(value) -> str:
    """Comparison form for a single extracted field.

    Whitespace is removed entirely rather than collapsed. OCR routinely loses
    the space in "Calder & Sons Hardware", and scoring that as a miss would
    measure the recogniser's spacing, not the extractor's field binding. This
    matches the convention used by the SROIE key-information task. Case is
    folded for the same reason.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        # 1234.0 and "1,234.00" are the same amount.
        return f"{value:.2f}".rstrip("0").rstrip(".")
    if isinstance(value, (int, bool)):
        return str(value)
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", "", text).casefold()


def fields_match(predicted, truth) -> bool:
    a, b = normalise_field(predicted), normalise_field(truth)
    if a == b:
        return True
    # Numeric fields that survived as strings on one side only.
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 0.005
    except (ValueError, AttributeError):
        return False


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def add(self, other: PRF) -> PRF:
        return PRF(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    def as_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.tp + self.fn,
        }


def score_fields(predicted: dict, truth: dict, keys: list[str]) -> tuple[PRF, dict[str, bool]]:
    """Per-field exact match under `normalise_field`.

    A field the model declined to fill counts as a false negative, not a free
    pass; a field it filled wrongly is both a false positive and a false
    negative, which is what makes precision meaningful here.
    """
    prf = PRF()
    detail: dict[str, bool] = {}
    for key in keys:
        want = truth.get(key)
        got = predicted.get(key)
        want_present = want not in (None, "", [], {})
        got_present = got not in (None, "", [], {})

        if not want_present and not got_present:
            continue
        if want_present and got_present and fields_match(got, want):
            prf.tp += 1
            detail[key] = True
            continue
        if got_present:
            prf.fp += 1
        if want_present:
            prf.fn += 1
        detail[key] = False
    return prf, detail


# --------------------------------------------------------------- forgery

@dataclass
class BinaryCounts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else 0.0

    @property
    def specificity(self) -> float:
        return self.tn / (self.tn + self.fp) if (self.tn + self.fp) else 0.0

    def as_dict(self) -> dict:
        return {
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "specificity": round(self.specificity, 4),
        }


def confusion(pairs: list[tuple[bool, bool]]) -> BinaryCounts:
    """pairs of (predicted_positive, actually_positive)."""
    c = BinaryCounts()
    for predicted, actual in pairs:
        if predicted and actual:
            c.tp += 1
        elif predicted and not actual:
            c.fp += 1
        elif not predicted and actual:
            c.fn += 1
        else:
            c.tn += 1
    return c
