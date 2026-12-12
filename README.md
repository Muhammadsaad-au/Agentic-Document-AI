# Agentic Document AI Pipeline

Multi-agent document intelligence on a LangGraph state machine: scanned or
photographed invoices, forms and ID cards go in; structured JSON comes out,
with an explainable forgery-flagging layer on top.

**It runs with no API key, no system binary and no network.** Every number below
was produced by the pipeline processing a 144-document corpus on an ordinary
laptop, and regenerates from a clean checkout with two commands.

```bash
pip install -r requirements.txt
python -m docai.data.build_corpus --seed 42     # 144 documents, reproducible
python -m eval.harness run && python -m eval.harness report
```

---

## Results

Full report: [`results/RESULTS.md`](results/RESULTS.md). Highlights:

| | |
|---|---|
| **OCR** | CER **0.042** mean over 114 Tier-1 pages (0.024 clean → 0.081 fax) |
| **Extraction** | invoice F1 **0.893** (P 0.963 / R 0.832) · ID card F1 **0.915** |
| **Forgery** | precision **0.864**, recall 0.475, specificity **0.960** |
| **Doc typing** | 75.0% over all 144 — the 36 misses are the 30 unreadable Urdu pages plus 6 |
| **Throughput** | 5.4 s/document median, single-threaded CPU |

Forgery recall is **not** uniform, and averaging it would hide the finding:

| Attack | Recall | Caught by |
|---|---:|---|
| `break_id_checksum` | 100% | check digit |
| `inflate_total` | 100% | `subtotal + tax ≠ total` |
| `edit_line_amount` | 87.5% | `qty × price ≠ amount` |
| `rollback_date` | 66.7% | due date precedes issue date |
| `copy_move` | 9.1% | — pixel forensics only |
| `splice_recompress` | 0% | — pixel forensics only |

The attacks that disturb the *arithmetic* are caught almost perfectly. The
attacks that only disturb *pixels* are essentially not caught, because the pixel
forensics did not survive realistic capture degradation — see below.

## The main finding

Three pixel-level forensics were built, measured, and switched off.

Per-flag precision over 114 Tier-1 documents, against a **0.351 tampered base
rate**:

| Flag | Detector | Precision | Lift vs base |
|---|---|---:|---:|
| `due_before_issue` | temporal | 1.000 | +0.649 |
| `line_item_math` | arithmetic | 0.875 | +0.524 |
| `id_checksum` | checksum | 0.833 | +0.482 |
| `total_math` | arithmetic | 0.800 | +0.449 |
| `noise_inconsistency` | forensic | 0.429 | +0.078 |
| `copy_move` | forensic | 0.350 | −0.001 |
| `ela_outlier` | forensic | **0.315** | **−0.036** |

Error Level Analysis scored *below chance*. Copy-move landed exactly on the base
rate. Both keep running and keep reporting their measurements, and neither
carries any weight in the decision ([ADR-0006](docs/adr/0006-pixel-forensics-do-not-vote.md)).

Silencing them moved system precision from 0.441 to **0.864**:

| Policy | Precision | Recall | F1 |
|---|---:|---:|---:|
| all flags vote | 0.441 | 0.650 | 0.525 |
| semantic only | 0.679 | 0.475 | 0.559 |
| semantic, `subtotal_sum` repaired | **0.864** | 0.475 | **0.613** |

Why they fail is not mysterious. The corpus applies perspective warp,
illumination gradients, sensor noise, downscaling and aggressive JPEG across
whole pages, and every one of those rewrites compression history and local noise
statistics far more violently than a pasted text block does. Documents compound
it: a page is *full* of legitimately identical regions — repeated glyphs, table
rules, a currency symbol recurring down a column at exact row pitch — so
copy-move's core assumption is simply false on this data.

The part that generalises: **a forger who repaints a total still has to keep
`subtotal + tax = total`, keep every line's `qty × price = amount`, keep the
lines summing to the subtotal, and keep the dates ordered.** Pixel forensics can
be defeated by re-encoding the page once. Arithmetic cannot be argued with.

## Architecture

```
ingest ──▶ ocr ──▶ [retry?] ──▶ extract ──▶ validate ──▶ decide ──┬─▶ JSON
   ▲        │                                                     │
   └────────┘                                                     └─▶ human review
```

Five agents, described in [`docs/architecture.md`](docs/architecture.md).

1. **Ingestion** — deskew, denoise, CLAHE, upscale.
2. **OCR / Vision** — routes by script: local engines for Latin, VLM for Arabic.
3. **Extraction** — LLM structured output *or* a deterministic layout parser.
4. **Validation** — semantic rules, pixel forensics, provenance → weighted flags.
5. **Orchestrator** — fuses authenticity, read quality and completeness; escalates.

The graph earns its place at two edges: retrying OCR when recognition is weak
(re-ingesting *without* denoise, since a bilateral filter erodes the thin
strokes that caused the poor read), and routing documents the system cannot
vouch for to a different exit. Everything else is a straight line and the code
says so.

### Deskew is the highest-leverage step in the pipeline

At 2.5° of rotation the right-hand cells of a table row sit ~45px below the
left-hand ones across a 1000px page — enough to split one logical row in two and
scramble every column-based extraction downstream. The original skew estimator
sized its dilation kernel from page width, so on a narrow receipt it never
bridged the word gaps and silently returned `0.00` on visibly tilted pages.

Replacing it with a projection-profile search moved scalar-field accuracy on a
sample from **33/54 to 53/54**, changing nothing else in the system.

## Everything runs offline

| Component | Default | Optional upgrade |
|---|---|---|
| OCR (Latin) | RapidOCR — pip-only ONNX, no binary | Tesseract, auto-detected on PATH |
| OCR (Arabic) | *degraded fallback, never auto-accepted* | Gemini / GPT-4o vision |
| Extraction | deterministic layout parser | Groq or Gemini structured output |

`capabilities()` detects what is actually present at runtime; `/health` reports
it, and the eval harness marks missing engines **unavailable** rather than
estimating a number for them.

## Quick start

```bash
pip install -r requirements.txt
python -m docai.data.build_corpus --seed 42
```

Process one document:

```bash
python -c "from docai.graph import process; from docai.rules.engine import explain; r = process('corpus/tier1/invoice/en_invoice_0000.jpg'); print(explain(r.validation))"
```

Serve the API:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Launch the demo UI:

```bash
python -m streamlit run ui/app.py
```

Run the tests (84 of them):

```bash
python -m pytest -q
```

## What it looks like

A tampered invoice, with nothing in the image marking it as such
([full trace](docs/worked-example.md)):

```
[ingestion   ] ok    483ms  deskew(+1.30 deg), bilateral-denoise, clahe, upscale->1600px
[ocr         ] ok  10710ms  rapidocr | script=latin | 24 blocks | conf 0.98
[extraction  ] ok     12ms  layout-parser | type=invoice | 10 fields populated
[validation  ] ok   1584ms  11 checks, 2 flags, authenticity 0.45 -> review
[orchestrator] ok      0ms  confidence 0.70 -> review

Decision: REVIEW (authenticity 0.45, 2 flags from 11 checks).
  [high] total_math (arithmetic, weight 0.55):
      Subtotal 4,383.04 + tax 219.15 = 4,602.19, but the total reads 8,283.94.
  [info] ela_outlier (forensic, weight 0.00):
      Recorded for analysis only; does not affect the decision.
```

That is the product: not "this document scores 0.45", but *which* arithmetic
statement on the page is false.

## Running the Urdu tier

Urdu needs a **Gemini** key (`GEMINI_API_KEY` in `.env`). A Groq key does *not*
help: Urdu breaks at the OCR step, and Groq is a text-only endpoint that is not
in the Arabic routing order at all.

Measured on a **4-document sample** with `gemini-3.5-flash`:

| Engine | CER | WER |
|---|---:|---:|
| rapidocr (local, out of its script) | 0.651 | 0.806 |
| gemini-3.5-flash | **0.269** | 0.311 |

That is the ADR-0001 thesis holding up: a vision model reads Urdu that a Latin
recogniser cannot. It is **a 4-document sample, not the 30-document benchmark** —
the full run was stopped by free-tier quota, and `results/RESULTS.md` still shows
the Tier-2 row as the local fallback rather than a VLM result.

Two things surfaced while wiring this up, both fixed:

- **`gemini-2.5-pro` is retired for new API keys.** It still appears in the
  `/models` listing and only a real call reveals the 404, so the default is now
  a model measured on this corpus, and a retirement produces an actionable error
  instead of a bare HTTP code.
- **The Tier-2 CER metric was partly measuring word order, not recognition.**
  Ground-truth rows were assembled left-to-right for every script, so a correct
  Urdu transcription was penalised for emitting `label: value` in reading order
  where the ground truth had `value :label`. Fixed in
  `OCRResult.reading_order`; the corpus was rebuilt and Latin ground truth was
  verified byte-identical, so Tier-1 numbers are unaffected.

### Not spending credits

Urdu pages are the only metered part of the system: one vision call each, about
30 s. To keep a key in `.env` but guarantee a run costs nothing:

```bash
DOCAI_DISABLE_METERED=1 python -m eval.harness run
```

Every metered provider then reports itself unavailable, Urdu falls back to the
local engine and is marked `degraded`, and `/health` says so explicitly.

## Honest limitations

- **Tier 2 (Urdu) is verified working but not fully benchmarked.** See below.
- **The Urdu corpus is Naskh, not Nastaliq.** This Pillow build lacks
  Raqm/HarfBuzz, and Nastaliq cannot be shaped without it. Nastaliq is
  substantially harder, so Tier-2 figures here are optimistic
  ([ADR-0003](docs/adr/0003-urdu-naskh-fallback.md)).
- **The CNIC check digit is invented.** NADRA publishes no algorithm, so there
  is nothing to validate against. It is named `synthetic_cnic_check_digit`
  everywhere and says so in its own flag messages. Luhn and ISO 7064 mod-97 are
  real and are tested against published vectors
  ([ADR-0002](docs/adr/0002-honest-checksums.md)).
- **Line items are the weak spot**: 51% of invoices get the row count exactly
  right. Rows lost to OCR are the main cause, which is also why `subtotal_sum`
  only reports over-sums.
- **The corpus is synthetic**, with three invoice layouts, clean fonts, no
  handwriting, stamps or signatures, and the tampering of a careless forger. A
  careful one re-encodes the whole page uniformly, which defeats ELA entirely —
  and is exactly why the arithmetic rules carry the system.

## Repository layout

```
docai/
  graph.py            LangGraph state machine
  schemas.py          typed contracts every stage shares
  config.py           runtime capability detection
  agents/             ingestion · ocr · extraction · validation
  ocr/                provider registry: rapidocr · tesseract · vlm
  llm/                layout_parser (deterministic) · providers (LLM)
  rules/              checksums · consistency · engine (scoring)
  forensics/          ela · copymove · noise · metadata
  data/               corpus generation, degradation, tamper injection
api/main.py           FastAPI service
ui/app.py             Streamlit demo
eval/harness.py       evaluation and reporting
docs/adr/             six architecture decision records
results/RESULTS.md    generated evaluation report
```

## Decision records

1. [VLM-first for Urdu OCR](docs/adr/0001-vlm-first-urdu-ocr.md)
2. [Do not claim CNIC checksum validation](docs/adr/0002-honest-checksums.md)
3. [The Urdu corpus is Naskh, not Nastaliq](docs/adr/0003-urdu-naskh-fallback.md)
4. [Demote the noise-residual detector](docs/adr/0004-noise-detector-advisory.md)
5. [The layout parser is a first-class extractor](docs/adr/0005-deterministic-extraction-fallback.md)
6. [No pixel forensic gets a vote](docs/adr/0006-pixel-forensics-do-not-vote.md)

Also: [architecture](docs/architecture.md) · [corpus design](docs/corpus.md) ·
[worked example](docs/worked-example.md)
