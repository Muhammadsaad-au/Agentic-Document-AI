# ADR-0004: Demote the noise-residual detector to advisory

**Status:** accepted, then generalised by ADR-0006
**Date:** 2026-08-23

## Context

The validation agent originally carried three weighted pixel forensics: Error
Level Analysis, copy-move matching, and noise-residual inconsistency. The noise
detector looks for regions whose sensor-noise variance sits outside the page's
own distribution, on the theory that content drawn after capture is locally too
clean, and content pasted from another capture is locally too noisy.

Two problems appeared once it was measured rather than assumed.

**It fired on everything.** The MAD denominator collapses towards zero on a page
that is mostly uniform paper, so ordinary variation scored in the hundreds of
sigma. Every document, genuine or not, drew a flag. That was a real bug, fixed
by flooring the scale against the page's own signal level.

**It still did not separate.** With the bug fixed, over a balanced sample of the
corpus:

| Class | median peak z | p25 | p75 |
|---|---:|---:|---:|
| tampered | 431.4 | 287.5 | 1004.4 |
| genuine | 367.6 | 207.0 | 457.2 |

No threshold anywhere on that range reached better than **0.52 precision** —
chance, at this base rate.

## Why it fails here

The corpus is realistically degraded on purpose. Its `photo` and `fax` capture
profiles apply perspective warp, illumination gradients, sensor noise,
rescaling and aggressive JPEG across the whole page. Every one of those rewrites
local noise statistics far more violently than a pasted text block does. The
tamper signal is real, but it sits well below the capture noise floor.

This is a property of the technique on realistically-degraded documents, not a
tuning failure. It would likely behave better on pristine born-digital scans.

## Decision

Keep the detector, keep its measurement, and give it **weight 0.0 and severity
INFO**. It is listed in `rules/engine.ADVISORY`, so it annotates a document and
never holds one. The raw `noise_peak_z` is still recorded in
`Validation.metrics` for every document, so the claim in this ADR stays
checkable and the eval harness sweeps it alongside the signals that do work.

## Consequences

The system loses nothing it actually had, and gains a false-positive rate low
enough to be usable, because the flags that remain are the ones that earn their
place: arithmetic, temporal ordering and published check digits.

**Follow-up.** This ADR assumed the other two pixel forensics were worth their
weight. Measuring them over the full corpus showed they were not either — ELA
scored *below* the tampered base rate. ADR-0006 extends the same treatment to
all three, and the conclusion here turned out to be a special case of a more
general one.

Leaving a chance-level detector wired into the score because it reads well in a
feature list would have quietly degraded every decision the system makes.
