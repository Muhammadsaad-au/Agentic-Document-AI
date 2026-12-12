# Architecture

## The graph

```mermaid
flowchart TD
    A[Document<br/><small>image or scan</small>] --> B

    subgraph ingestion [1 · Ingestion Agent]
        B[deskew → denoise → CLAHE → upscale]
    end

    B --> C

    subgraph ocr [2 · OCR / Vision Agent]
        C{script?}
        C -->|Latin| D[RapidOCR / Tesseract<br/><small>local, free</small>]
        C -->|Arabic| E[Gemini / GPT-4o vision<br/><small>metered — ADR-0001</small>]
        C -->|Arabic, no key| F[local engine<br/><small>marked degraded</small>]
    end

    D --> G
    E --> G
    F --> G
    G{mean confidence<br/>below 0.55?}
    G -->|yes, budget left| B2[re-ingest without denoise]
    B2 --> B
    G -->|no| H

    subgraph extraction [3 · Extraction Agent]
        H[LLM structured output<br/>· or ·<br/>deterministic layout parser]
    end

    H --> I

    subgraph validation [4 · Validation / Forgery Agent]
        I[semantic rules<br/><small>arithmetic · dates · checksums</small>]
        J[pixel forensics<br/><small>advisory only — ADR-0006</small>]
        K[provenance<br/><small>EXIF</small>]
        I --> L[weighted noisy-OR<br/>→ flags + score]
        J -. recorded, weight 0 .-> L
        K --> L
    end

    L --> M

    subgraph orchestrator [5 · Orchestrator]
        M{fuse authenticity,<br/>read quality,<br/>completeness}
    end

    M -->|accept| N[structured JSON]
    M -->|review / reject| O[human review queue]
```

## Why a state machine at all

Most of this pipeline is a straight line, and pretending otherwise would be
architecture theatre. The graph earns its place at exactly two points.

**The retry edge after OCR.** A page that comes back with weak recognition is
re-ingested with different preprocessing and read again, rather than being
pushed forward to produce confident nonsense. Denoising is disabled on the
retry, because a bilateral filter that cleans up sensor noise also erodes thin
strokes, and on a faint scan that erosion is what caused the poor read in the
first place.

**The escalation edge after the decision.** Documents the system cannot vouch
for leave by a different exit than documents it can.

Everything else is sequential, and the code says so rather than dressing it up.

## The five agents

### 1 · Ingestion — `docai/agents/ingestion.py`

Deskew first, and it matters more than it sounds. At 2.5 degrees of rotation the
right-hand cells of a table row sit roughly 45px below the left-hand ones across
a 1000px page — enough to split one logical row into two and scramble every
column-based extraction downstream.

Skew is estimated by **projection profiling**: rotate a downscaled binary copy
through a range of angles and score how sharply the ink concentrates into
horizontal bands. An earlier implementation dilated words into lines and
averaged the angles of their bounding rectangles; it sized the dilation kernel
from page width, so on a narrow receipt the kernel never bridged the word gaps
and it reported 0.00 on visibly tilted pages.

Then edge-preserving denoise, CLAHE on luminance only, and upscaling with an
unsharp pass for captures below the recogniser's comfortable text height.

### 2 · OCR / Vision — `docai/agents/ocr.py`, `docai/ocr/`

Every engine implements one `OCRProvider` interface and returns the same
`OCRResult`, so nothing downstream knows which engine ran.

Script is decided twice on purpose. A cheap connected-component geometry
estimate decides whether a metered VLM call is justified *before* paying for it
— Arabic script is cursive, so its components are wider and fewer per unit of
ink than Latin. The text that comes back then gives an authoritative reading,
and a disagreement between the two is recorded on the trace.

Routing policy lives in one readable function in `docai/ocr/registry.py`:
Latin goes to the cheapest capable local engine, Arabic goes VLM-first, and if
no VLM is configured the fallback is marked `degraded` so the orchestrator
refuses to auto-accept it.

### 3 · Extraction — `docai/agents/extraction.py`

Two interchangeable back ends behind one interface: an LLM structured-output
call when a key is configured, and a deterministic layout parser otherwise. Both
fill the same pydantic models, so a hallucinated or malformed LLM response fails
loudly here instead of corrupting validation — and when it does fail, the parser
picks it up rather than the request returning nothing. See ADR-0005.

The prompt is strict about one unusual thing: **never reconcile the numbers**.
An extractor that helpfully "corrects" a total so the arithmetic works would
destroy the single strongest forgery signal in the system.

### 4 · Validation / Forgery — `docai/agents/validation.py`

Three independent families over the same document:

| Family | Checks | Why it is hard to defeat |
|---|---|---|
| **Semantic** | line-item maths, subtotal sum, total = subtotal + tax, date ordering, Luhn, ISO 7064 mod-97 | arithmetic cannot be argued with |
| **Forensic** | ELA, copy-move, noise residual | *advisory only* — none beat the base rate on this corpus (ADR-0006) |
| **Provenance** | EXIF editor signatures, quantisation tables | free, occasionally decisive |

Independence was the design intent: a forger who defeats the pixel forensics with
a clean full-page re-encode still has to make the arithmetic add up.

Measurement only half-vindicated it. The arithmetic and checksum rules reach
0.80-1.00 precision. The pixel forensics reach the base rate or worse once the
pages are realistically degraded, so they are recorded but do not vote
(ADR-0006). The system is precise about the attacks it can see, and explicit
about the ones it cannot.

### 5 · Orchestrator — `docai/graph.py`

Fuses three separate things into one confidence number, because they fail
independently:

```
confidence = 0.5 · authenticity + 0.3 · OCR read quality + 0.2 · field completeness
```

A pristine read of a forged document and a garbled read of a genuine one are
both untrustworthy, for different reasons, and both need to surface.

## Scoring

Flags combine by **noisy-OR** over their weights:

```
authenticity = Π (1 − weightᵢ)
```

Independent weak signals accumulate, no single weak signal can condemn a
document, and one strong arithmetic contradiction drops the score far enough on
its own to force review.

Weights are hand-set from how *defeasible* each signal is, and they are visible
in one place so they can be argued with:

| Flag | Detector | Weight | Reasoning |
|---|---|---:|---|
| `total_math` | arithmetic | 0.55 | not defeasible |
| `id_checksum` | checksum | 0.55 | not defeasible (synthetic scheme — ADR-0002) |
| `due_before_issue` | temporal | 0.50 | not defeasible |
| `line_item_math` | arithmetic | 0.45 | not defeasible |
| `subtotal_sum` | arithmetic | 0.45 | not defeasible |
| `invalid_iban` | checksum | 0.40 | real standard, ISO 7064 |
| `editor_metadata` | provenance | 0.30 | suggestive; scanners strip EXIF too |
| `copy_move` | forensic | **0.00** | measured precision 0.350 vs 0.351 base rate — ADR-0006 |
| `ela_outlier` | forensic | **0.00** | measured precision 0.315, *below* base rate — ADR-0006 |
| `noise_inconsistency` | forensic | **0.00** | no separation measured — ADR-0004 |

Weights of **0.00** are not placeholders. They are detectors that were built,
measured, and found not to separate tampered from genuine pages on this corpus.
They keep running and keep reporting, because the measurement is what justifies
the zero.

The decision boundaries (`REJECT_BELOW = 0.35`, `REVIEW_BELOW = 0.75`) were
chosen on the synthetic corpus, and the eval harness prints the full threshold
sweep so the choice is visible rather than asserted.

## Data flow contracts

```
Path → (np.ndarray, Provenance)          ingestion
np.ndarray → OCRResult                    ocr        (blocks carry text + box + confidence)
OCRResult → Extraction                    extraction (typed pydantic, per-field confidence)
(image, Extraction, OCRResult) → Validation          (flags carry evidence)
Validation → PipelineResult               orchestrator
```

Every stage is independently testable, and every stage is allowed to fail
without taking the graph down — `OCRProvider.read` catches engine exceptions and
returns an `OCRResult` carrying the error, because OCR engines fail in creative
ways.
