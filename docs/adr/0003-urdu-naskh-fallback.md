# ADR-0003: The synthetic Urdu corpus is Naskh, not Nastaliq

**Status:** accepted
**Date:** 2026-08-23

## Context

Tier 2 needs structured Urdu documents. No public dataset of Urdu invoices or
forms with field-level ground truth exists, so the corpus is template-generated
with real Urdu fonts.

Rendering Urdu correctly requires a shaping engine. Arabic-script letters change
form by position and join into ligatures; drawing code points left to right
produces disconnected, reversed nonsense. Pillow delegates shaping to Raqm,
which wraps HarfBuzz — and the Pillow wheel on the development machine is built
**without Raqm** (`PIL.features.check("raqm")` returns False).

The workaround is `arabic-reshaper` plus `python-bidi`: map code points to
Arabic Presentation Forms, then reorder to visual order manually. This works,
but only for fonts that *contain* presentation-form glyphs.

Measured on this machine:

| Font | Style | Result |
|---|---|---|
| Noto Naskh Arabic | Naskh | renders correctly |
| Amiri | Naskh | renders correctly |
| Noto Nastaliq Urdu | Nastaliq | **tofu** — no presentation forms; needs real shaping |

Nastaliq cannot be faked this way. Its cascading baseline is produced by the
shaper at layout time, not by substituting precomposed glyphs.

## Decision

Generate the Tier-2 corpus in Naskh, using Noto Naskh Arabic and Amiri, and
state the limitation everywhere Tier-2 numbers appear.

## Consequences

This makes the corpus **easier** than the real Tier-2 target. The literature
this project cites is explicit that VLMs hold up on Naskh and degrade on
Nastaliq, so a good Naskh result must not be read as a Nastaliq result. Tier-2
figures in `results/RESULTS.md` are labelled "Urdu/Naskh" for exactly this
reason.

The pipeline itself is unaffected. Script detection, RTL-aware parsing and VLM
routing are script-level concerns, not style-level ones; only the difficulty of
the test data changes.

## How to lift it

Install a Pillow built with Raqm, or rasterise through `uharfbuzz` directly,
then add `NotoNastaliqUrdu.ttf` — already vendored in `assets/fonts/` — to the
font pool in `docai/data/render.py`. `capabilities().raqm` already reports
whether the current environment can do this, and the note surfaces in `/health`
and in the eval report.
