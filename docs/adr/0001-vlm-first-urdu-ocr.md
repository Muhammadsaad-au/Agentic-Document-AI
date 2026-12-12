# ADR-0001: VLM-first for Urdu OCR, with a fine-tuned recogniser as ablation only

**Status:** accepted
**Date:** 2026-08-23

## Context

Tier 2 of this project reads Urdu documents. The obvious instinct, given prior
work on TrOCR and CER/WER evaluation, is to fine-tune a recogniser.

Nastaliq is the problem. It is not merely a different alphabet from Latin; it is
a calligraphic style with steep cascading baselines, heavy ligature nesting, and
glyph shapes that change with position and neighbour. Character segmentation,
which classic recognisers depend on, is close to ill-defined. The published
numbers reflect this: on the OpenITI-Nastaliq corpus a TrOCR baseline reaches
WER 0.422 while Gemini-2.5-Pro reaches 0.303, and on the Urdu Newspaper
Benchmark the gap widens further (see "From Press to Pixels: Evolving Urdu Text
Recognition", LREC 2026). Naskh is far easier for every engine; Nastaliq is
where they separate.

## Decision

Route Arabic-script documents to a vision-LLM first. Keep a fine-tuned
recogniser as an *ablation* whose purpose is to demonstrate why the routing
decision was made, not to serve traffic.

## Consequences

**Good.** We inherit the strongest published Nastaliq accuracy without training
anything, which removes a multi-week training and data-collection task that
would most likely have produced a worse recogniser. It also fits the agentic
framing: the OCR agent's interesting job becomes *deciding what to spend*
rather than running a model.

**Bad.** The Tier-2 path is metered and needs the network, so it is the one part
of the system that cannot run offline. Latency is an API round trip rather than
local inference. And a VLM returns prose, not boxes, so Tier 2 loses the layout
geometry the deterministic parser relies on for Tier 1 — Urdu extraction has to
lean on reading order alone.

**Mitigations.** `docai/ocr/registry.py` routes Latin work to local engines so no
metered call is made where it buys nothing. When no VLM key is configured the
router falls back to a local engine but marks the decision `degraded`, and
`node_decide` refuses to auto-accept a degraded read. The failure mode is a
document held for review, never a page of confident nonsense.

## Measured, 2026-08-23

With a Gemini key configured, on a 4-document Urdu sample from this corpus:

| Engine | CER | WER |
|---|---:|---:|
| rapidocr (local, run outside its script) | 0.651 | 0.806 |
| gemini-3.5-flash | **0.269** | 0.311 |

The decision holds. Three caveats keep it honest: this is four documents rather
than the thirty-document benchmark (free-tier quota stopped the full run); the
corpus is Naskh, which is the easy case (ADR-0003); and the numbers only became
meaningful after fixing a metric bug — ground-truth rows were assembled
left-to-right for every script, so a correct Urdu transcription was penalised
for emitting `label: value` in reading order. Before that fix the same model
scored 0.088 against a mis-ordered reference, which looked better and meant less.

Operationally, one thing worth recording: the pinned default `gemini-2.5-pro`
was **retired for new API keys** and answered 404 while still appearing in the
`/models` listing. Nothing but a live call surfaces that, which is an argument
for treating a pinned model as a dependency with an expiry date.

## How Arabic pages are actually detected (added after a live failure)

The original router guessed the script from image geometry *before* running any
engine. Measured over the corpus, that guess answered "latin" for 12/12 Urdu
pages and 12/12 Latin pages - no discriminating power whatsoever. Adaptive
thresholding fragments Naskh ligatures rather than joining them, so the
"cursive components are wider" premise does not hold, and both page families
carry plenty of Latin digits.

The failure was silent and total: Urdu pages routed to the Latin engine, came
back with confident nonsense (`S Jy`, `Sukli`) at mean confidence 0.91, and the
vision model this ADR exists to justify was **never called at all**. It went
unnoticed because every Urdu test had constructed the VLM provider directly,
bypassing the router.

The order is now inverted. Read with the cheapest local engine first, then ask a
question that can actually be answered from evidence: *did that engine explain
the page?* Two measured signals:

| group | mean confidence | ink coverage |
|---|---|---|
| Urdu | 0.835 - 0.947 | 0.310 - 0.669 |
| Latin (fax) | 0.862 - 0.973 | 0.303 - 0.815 |
| Latin (other) | 0.954 - 0.993 | 0.537 - 0.852 |

Neither separates alone - degraded fax pages look unread but are genuinely
Latin. Requiring both (`confidence < 0.92` **and** `coverage < 0.68`) escalates
28 of 30 Urdu pages and only 2 Latin pages. That precision matters because
escalation is the only step in the pipeline that spends money.

The lesson generalises past this project: a pre-flight classifier that decides
whether to spend money should be measured against the thing it is classifying,
not assumed from a plausible story about geometry.

## What this repository actually demonstrates

Without a VLM key the Tier-2 rows in `results/RESULTS.md` report a local Latin
model being run outside its competence, and the CER is correspondingly terrible.
That number is the evidence for this ADR rather than an embarrassment: it is
what "classic OCR does not read this script" looks like when it is measured
instead of asserted.
