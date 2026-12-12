# ADR-0006: No pixel forensic gets a vote

**Status:** accepted
**Date:** 2026-08-23
**Supersedes the weighting in:** ADR-0004 (which demoted only the noise detector)

## Context

The validation agent runs three pixel-level forensics — Error Level Analysis,
copy-move keypoint matching, and noise-residual inconsistency — alongside the
semantic rules. ADR-0004 already demoted the noise detector on measured
evidence. The first full run of the harness over all 144 documents measured the
other two properly, and the result was worse than expected.

Per-flag precision over the 114 Tier-1 documents. **The tampered base rate is
0.351**, so any detector scoring near that is telling us nothing:

| Flag | Detector | On tampered | On genuine | Precision | Lift vs base |
|---|---|---:|---:|---:|---:|
| `due_before_issue` | temporal | 2 | 0 | 1.000 | +0.649 |
| `field_type_mismatch` | rule | 1 | 0 | 1.000 | +0.649 |
| `line_item_math` | arithmetic | 7 | 1 | 0.875 | +0.524 |
| `id_checksum` | checksum | 5 | 1 | 0.833 | +0.482 |
| `total_math` | arithmetic | 4 | 1 | 0.800 | +0.449 |
| `subtotal_sum` | arithmetic | 7 | 7 | 0.500 | +0.149 |
| `noise_inconsistency` | forensic | 6 | 8 | 0.429 | +0.078 |
| `copy_move` | forensic | 14 | 26 | 0.350 | −0.001 |
| `ela_outlier` | forensic | 29 | 63 | **0.315** | **−0.036** |

ELA scored *below* the base rate. Flagging every document at random would have
been marginally more accurate than believing it.

A raw threshold sweep over the underlying measurements agrees: the best F1 any
threshold could reach was 0.545 for `ela_peak_ratio`, 0.524 for `noise_peak_z`
and 0.519 for `copymove_blocks` — against ~0.52 for flagging everything. There
is no operating point because there is no signal.

## An uncomfortable detail

Copy-move was tuned earlier against a hand-picked sample of 12 tampered and 18
genuine documents, where it measured precision 0.71. On the full corpus it
measured 0.350. **The sample was not representative and the tuning was
overfitting**, which is the ordinary way a detector comes to look better than it
is. The full-corpus number is the one that counts, and the earlier figure has
been corrected everywhere it appeared.

## Why the forensics fail here

The corpus is realistically degraded on purpose: `photo` and `fax` profiles
apply perspective warp, illumination gradients, sensor noise, downscaling and
aggressive JPEG across the entire page. Every one of those operations rewrites
compression history and local noise statistics far more violently than a pasted
text block does. The tamper signal is real, and it is buried.

Documents make it worse in a second, independent way. A page is *full* of
legitimately identical regions — repeated glyphs, table rules, a currency symbol
recurring down a column at exact row pitch. Copy-move detection assumes
duplicated content is suspicious, and on documents that assumption is simply
false. Two guards helped (verify the regions match pixel-for-pixel; reject
displacements belonging to a repeating lattice, since a clone has two copies and
a table has many) but not nearly enough.

## Decision

All three pixel forensics keep running, keep recording their measurements in
`Validation.metrics`, and keep rendering their regions in the demo UI. None of
them carries weight. All three are listed in `rules/engine.ADVISORY`.

Decisions are made by the semantic layer: arithmetic, temporal ordering and
published check digits.

## Consequences

Measured on the Tier-1 corpus, moving from "everything votes" to "semantic only,
with the repaired `subtotal_sum`":

| Policy | Precision | Recall | F1 |
|---|---:|---:|---:|
| all flags vote | 0.441 | 0.650 | 0.525 |
| semantic only | 0.679 | 0.475 | 0.559 |
| semantic, `subtotal_sum` repaired | **0.864** | 0.475 | **0.613** |

Precision nearly doubles. Recall falls, and that fall is the honest part: the
`splice_recompress` and `copy_move` attacks leave the arithmetic intact and are
only visible to pixel forensics, so with the forensics silenced those attacks go
undetected. The report states this per attack type rather than burying it in an
average.

This is the real finding of the project, and it generalises beyond the corpus:
**a forger who repaints a total still has to keep `subtotal + tax = total`, keep
every line's `qty × price = amount`, keep the lines summing to the subtotal, and
keep the dates ordered.** Pixel forensics can be defeated by re-encoding the
whole page once. Arithmetic cannot be argued with.

## What would change this

Pristine born-digital PDFs, or scans from a single controlled device, would
remove most of the noise these detectors are drowning in, and they would likely
be worth their weight again. The right design is therefore not to delete them
but to keep them measured and switchable — which is what `ADVISORY` is.
