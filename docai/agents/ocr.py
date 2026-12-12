"""OCR / vision agent - read the page, then decide whether the read is worth trusting.

The original design guessed the script from image geometry *before* running any
engine, on the theory that Arabic script is cursive and so produces wider, fewer
connected components than Latin. Measured over the corpus, that guess returned
"latin" for 12/12 Urdu pages and 12/12 Latin pages: no discriminating power at
all. Adaptive thresholding fragments Naskh ligatures rather than joining them,
and both page families carry plenty of Latin digits. Worse, the failure was
silent - Urdu pages routed to the Latin engine, came back with confident
nonsense, and never reached the vision model at all.

So the order is inverted. Read the page with the cheapest local engine first,
then ask a question we can actually answer: **did that engine explain the
page?** Two signals, both measured on the corpus:

* **mean confidence** - Urdu pages read by a Latin model top out at 0.947,
  while Latin pages start at 0.862 (fax) and are usually above 0.95;
* **ink coverage** - the share of the page's ink that falls inside a recognised
  box. A Latin engine on an Urdu page finds the digits and misses the script,
  leaving most of the ink unexplained.

Neither separates alone; together they do. When a page looks unexplained and a
vision model is configured, we escalate and pay for one call. When none is
configured we keep the local read but mark it `degraded`, so the orchestrator
refuses to auto-accept it.

This costs one extra local OCR pass on Urdu pages. It buys a routing decision
based on evidence instead of a guess that never worked.
"""
from __future__ import annotations

import cv2
import numpy as np

from docai.config import settings
from docai.ocr.registry import RouteDecision, available_engines, route
from docai.schemas import OCRResult, Script
from docai.scriptid import detect_from_text

#: Escalate only when *both* signals agree the page was not explained.
#:
#: Measured over 30 Urdu, 23 Latin-fax and 24 other Latin pages:
#:
#:   group        mean confidence   ink coverage
#:   urdu         0.835 - 0.947     0.310 - 0.669
#:   latin (fax)  0.862 - 0.973     0.303 - 0.815
#:   latin (rest) 0.954 - 0.993     0.537 - 0.852
#:
#: Fax pages are the hard case: degraded enough to look unread, but genuinely
#: Latin. Requiring both signals separates them - at these thresholds the rule
#: escalates 28 of 30 Urdu pages and only 2 Latin pages (F1 0.93). A looser
#: 0.95/0.72 caught all 30 but escalated 9 Latin pages, and escalation is the
#: only step in the pipeline that costs money.
#:
#: Tuned on this corpus, so treat them as calibrated rather than universal.
CONFIDENCE_CEILING = 0.92
COVERAGE_CEILING = 0.68


class OCROutcome:
    __slots__ = ("result", "script", "route", "script_source", "disagreement",
                 "escalated", "explained")

    def __init__(self, result: OCRResult, script: Script, decision: RouteDecision,
                 script_source: str, disagreement: bool, escalated: bool = False,
                 explained: float = 1.0) -> None:
        self.result = result
        self.script = script
        self.route = decision
        self.script_source = script_source
        self.disagreement = disagreement
        #: True when a metered engine was paid for after the local read failed.
        self.escalated = escalated
        #: Share of page ink the first engine accounted for.
        self.explained = explained


def ink_coverage(image: np.ndarray, result: OCRResult) -> float:
    """Share of the page's ink that falls inside a recognised text box.

    A blunt instrument on purpose: it asks whether the engine *saw* the marks,
    not whether it read them correctly.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    ) > 0
    total = int(ink.sum())
    if total == 0:
        return 1.0
    mask = np.zeros(ink.shape, dtype=bool)
    for block in result.blocks:
        x0, y0, x1, y1 = block.box
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return float((ink & mask).sum() / total)


def _vlm_available() -> bool:
    engines = available_engines()
    return bool(engines.get("gemini-vlm") or engines.get("openai-vlm"))


def run(image: np.ndarray, script_hint: Script | None = None) -> OCROutcome:
    # An explicit hint from the caller always wins - the API and the demo UI
    # both expose it, and it is the cheapest way to skip the guessing entirely.
    if script_hint is not None:
        decision = route(script_hint)
        result = decision.provider.read(image)
        return OCROutcome(result, script_hint, decision,
                          "caller hint", disagreement=False,
                          escalated=decision.provider.metered)

    forced = settings().force_ocr_engine
    if forced:
        decision = route(Script.LATIN)
        result = decision.provider.read(image)
        observed, _c = detect_from_text(result.text)
        return OCROutcome(result, observed if observed is not Script.UNKNOWN else Script.LATIN,
                          decision, f"forced engine {forced}", disagreement=False)

    # 1. Cheapest local read.
    decision = route(Script.LATIN)
    result = decision.provider.read(image)
    observed, confidence = detect_from_text(result.text)
    coverage = ink_coverage(image, result) if result.blocks else 0.0

    # 2. Did that engine explain the page?
    unexplained = (
        not result.blocks
        or (result.mean_confidence < CONFIDENCE_CEILING and coverage < COVERAGE_CEILING)
    )

    if observed is Script.ARABIC and confidence > 0.6:
        # The local engine actually produced Arabic text - believe it outright.
        return OCROutcome(result, Script.ARABIC, decision,
                          "recognised text is Arabic script", disagreement=False,
                          explained=coverage)

    if not unexplained:
        script = observed if observed is not Script.UNKNOWN else Script.LATIN
        return OCROutcome(result, script, decision,
                          f"local read explained the page "
                          f"(conf {result.mean_confidence:.2f}, ink coverage {coverage:.2f})",
                          disagreement=False, explained=coverage)

    # 3. Unexplained. Escalate if we can, otherwise say so loudly.
    if _vlm_available():
        escalated_decision = route(Script.ARABIC)
        escalated_result = escalated_decision.provider.read(image)
        if escalated_result.blocks and not escalated_result.error:
            observed_after, _c = detect_from_text(escalated_result.text)
            return OCROutcome(
                escalated_result,
                observed_after if observed_after is not Script.UNKNOWN else Script.ARABIC,
                escalated_decision,
                (f"local read left {1 - coverage:.0%} of the page's ink unexplained "
                 f"at confidence {result.mean_confidence:.2f}; escalated to a vision model"),
                disagreement=True, escalated=True, explained=coverage,
            )
        # Escalation failed (quota, network). Keep the local read, flag it.
        return OCROutcome(
            result, Script.UNKNOWN, RouteDecision(
                decision.provider,
                f"vision escalation failed ({escalated_result.error}); "
                "falling back to the local read",
                degraded=True,
            ),
            "escalation failed", disagreement=True, explained=coverage,
        )

    return OCROutcome(
        result, Script.UNKNOWN,
        RouteDecision(
            decision.provider,
            (f"local engine left {1 - coverage:.0%} of the page's ink unexplained "
             f"and no vision model is configured"),
            degraded=True,
        ),
        "page not explained by the local engine", disagreement=True, explained=coverage,
    )


def rerun_with(image: np.ndarray, engine: str) -> OCRResult:
    """Second attempt on an explicit engine, used by the retry policy."""
    from docai.ocr.registry import build

    return build(engine).read(image)
