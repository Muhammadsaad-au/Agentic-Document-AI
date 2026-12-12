"""Flag aggregation and the accept / review / reject decision.

Deliberately not a learned classifier. The claim this project makes is that a
reviewer can see *why* a document was held, so the score has to be a readable
function of named flags rather than a number falling out of a model.

Combination is noisy-OR over flag weights:

    authenticity = product over flags of (1 - weight)

which has the properties we want: independent weak signals accumulate, no
single weak signal can condemn a document, and one strong arithmetic
contradiction (weight 0.55) drops the score far enough on its own to force
review. Weights are hand-set from how defeasible each signal is - arithmetic
and check digits high, pixel forensics low - and are listed in one table below
so they can be argued with.
"""
from __future__ import annotations

from docai.schemas import Decision, Flag, Severity, Validation

#: Where the decision boundaries sit. Tuned on the synthetic corpus; the eval
#: harness reports the full sweep so the choice is visible, not asserted.
REJECT_BELOW = 0.35
REVIEW_BELOW = 0.75

#: Flags that are advisory only - they annotate, they never hold a document.
#: The three pixel forensics are here on measured evidence, not on taste:
#: none of them beat the tampered base rate on the corpus (ADR-0004, ADR-0006).
ADVISORY = frozenset({"missing_field", "low_ocr_confidence", "no_exif",
                      "noise_inconsistency", "ela_outlier", "copy_move"})


def combine(flags: list[Flag]) -> float:
    score = 1.0
    for f in flags:
        score *= max(0.0, 1.0 - max(0.0, min(1.0, f.weight)))
    return round(score, 4)


def decide(score: float, flags: list[Flag]) -> Decision:
    hard = [f for f in flags if f.severity is Severity.HIGH and f.code not in ADVISORY]
    if score < REJECT_BELOW or len(hard) >= 2:
        return Decision.REJECT
    if score < REVIEW_BELOW or hard:
        return Decision.REVIEW
    return Decision.ACCEPT


def summarise(flags: list[Flag], checks_run: list[str]) -> Validation:
    ordered = sorted(
        flags,
        key=lambda f: (-f.weight, {"high": 0, "medium": 1, "low": 2, "info": 3}[f.severity.value]),
    )
    score = combine(ordered)
    return Validation(
        flags=ordered,
        authenticity_score=score,
        decision=decide(score, ordered),
        checks_run=checks_run,
    )


def explain(v: Validation) -> str:
    """Plain-English rationale. This is the product, not a debug aid."""
    if not v.flags:
        return (
            f"No anomalies detected across {len(v.checks_run)} checks "
            f"({', '.join(v.checks_run)}). Authenticity score {v.authenticity_score:.2f}."
        )
    lines = [
        f"Decision: {v.decision.value.upper()} (authenticity {v.authenticity_score:.2f}, "
        f"{len(v.flags)} flag{'s' if len(v.flags) != 1 else ''} from {len(v.checks_run)} checks)."
    ]
    for f in v.flags:
        lines.append(f"  [{f.severity.value:<6}] {f.code} ({f.detector}, weight {f.weight:.2f}): {f.message}")
    return "\n".join(lines)
