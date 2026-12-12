# The synthetic corpus

```bash
python -m docai.data.build_corpus --seed 42
```

144 documents, rebuilt byte-identically from the seed. No downloads, no licence
friction, no API keys.

## Why generated rather than SROIE and FUNSD

The proposal named SROIE and FUNSD. Three things pushed the corpus to being
generated instead, and only the first is about convenience.

**Forgery detection needs paired data.** SROIE and FUNSD contain no tampered
documents. Precision and recall for a forgery detector require genuine and
tampered versions of comparable documents with the manipulation known exactly —
which region was altered, by what, and which detector *should* see it. That
cannot be annotated after the fact; it has to be generated.

**The ground truth has to follow the pixels.** When an attack repaints a total,
the manifest's `fields` must show the repainted value, or the extraction eval
punishes a correct read. The generator updates both together. (This bit us: the
copy-move attack originally changed pixels without updating the record.)

**Reproducibility.** Everything in `results/RESULTS.md` regenerates on a clean
checkout.

Adapters for the real datasets remain straightforward — everything downstream
reads one manifest format, so a SROIE loader only has to emit the same rows.

## Composition

| Slice | Count |
|---|---:|
| Tier 1 — English invoices | 60 |
| Tier 1 — ID cards | 30 |
| Tier 1 — key-value forms | 24 |
| Tier 2 — Urdu invoices (Naskh, ADR-0003) | 30 |
| **Total** | **144** |
| Tampered | 52 (36%) |

### Layout variety

Three invoice templates, so nothing succeeds by memorising one design:

- **classic** — vendor block top-left, right-aligned metadata, ruled item table
- **banded** — coloured header band, two-column metadata grid, zebra table rows
- **compact** — narrow receipt, stacked `qty × price` lines, *no table header*

The compact template exists specifically to break the table-header strategy and
force the header-less line-item path.

### Capture profiles

Applied after rendering, before saving. Without them every engine scores ~0 CER
on clean synthetic text and the evaluation means nothing.

| Profile | Share | Operations |
|---|---:|---|
| `clean` | 14% | crop, JPEG q95 |
| `scan` | 38% | rotate ±2.6°, illumination gradient, sensor noise, slight blur, JPEG q72–88 |
| `photo` | 31% | rotate ±4.5°, perspective warp, strong illumination gradient, noise, blur, JPEG q62–82 |
| `fax` | 17% | rotate, downscale 55–72%, adaptive threshold to bilevel, heavy noise, JPEG q55–72 |

## Attacks

Each is chosen so at least one *independent* detector can find it. Nothing in
the saved image marks a document as tampered — the label lives only in the
manifest.

| Attack | n | What it does | Should be caught by |
|---|---:|---|---|
| `copy_move` | 14 | clones one text region over another | copy-move forensic; field-type rules when a name lands in a date field |
| `edit_line_amount` | 10 | repaints one line's amount | `line_item_math` **and** `subtotal_sum` |
| `splice_recompress` | 10 | re-encodes a block at q30–45 and pastes it back | ELA |
| `rollback_date` | 7 | moves the due date before the issue date | `due_before_issue` |
| `inflate_total` | 6 | repaints the total 1.4–3× | `total_math` |
| `break_id_checksum` | 5 | alters a CNIC body digit, keeps the printed check digit | `id_checksum` (synthetic scheme, ADR-0002) |

The repainting attacks are deliberately realistic: the replacement is drawn in a
*different font family* from the original and the patch is locally re-encoded at
lower JPEG quality, which is exactly the double-compression boundary ELA looks
for.

## Manifest format

One JSON object per line in `corpus/manifest.jsonl`:

```json
{
  "doc_id": "en_invoice_0042",
  "doc_type": "invoice",
  "script": "latin",
  "tier": 1,
  "template": "banded",
  "image": "tier1/invoice/en_invoice_0042.jpg",
  "sha256": "...",
  "capture": {"profile": "photo", "rotation_deg": -3.1, "jpeg_quality": 74},
  "fields": { "invoice_no": "...", "total": 16745.81, "line_items": [...] },
  "text": "ground-truth text in reading order",
  "tamper": {
    "label": "tampered",
    "kind": "inflate_total",
    "description": "Invoice total repainted from 5,581.94 to 16,745.81",
    "regions": [[1341, 926, 1476, 961]],
    "detectable_by": ["arithmetic:subtotal_plus_tax", "forensic:ela"]
  }
}
```

`text` is produced by the same reading-order algorithm the pipeline uses to
serialise OCR output, so CER is measured between comparable orderings rather
than punishing the engine for a layout choice.

## Honest limitations

- **Naskh, not Nastaliq** for Urdu (ADR-0003). The literature is explicit that
  Nastaliq is far harder, so Tier-2 numbers here are optimistic for the real
  Tier-2 target.
- **Synthetic layouts.** Three invoice designs is variety, not the long tail. A
  real vendor population has hundreds.
- **Synthetic tampering.** These are the attacks of a careless forger. A careful
  one re-encodes the whole page uniformly after editing, which defeats ELA
  entirely — and is precisely why the arithmetic rules carry the system.
- **Clean fonts.** No handwriting, no stamps, no overlapping signatures, no
  staple holes or coffee.
