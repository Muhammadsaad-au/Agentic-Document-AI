# Worked example

A tampered invoice from the corpus (`en_invoice_0008`). The manifest records the
attack as **inflate_total** — Invoice total repainted from 4,602.19 to 8,283.94 — but nothing
in the image itself says so.

## Agent trace

```
[ingestion   ] ok        483ms  deskew(+1.30 deg), bilateral-denoise, clahe, upscale->1600px + unsharp
[ocr         ] ok      10710ms  rapidocr | script=latin (image geometry (confidence 1.00)) | 24 blocks | conf 0.98 | cheapest available local engine for latin
[extraction  ] ok         12ms  layout-parser | type=invoice | 10 fields populated
[validation  ] ok       1584ms  11 checks, 2 flags, authenticity 0.45 -> review
[orchestrator] ok          0ms  confidence 0.70 (authenticity 0.45, read 0.98, completeness 0.91) -> review
[human-review] ok          0ms  queued for manual review; leading reason: Subtotal 4,383.04 + tax 219.15 = 4,602.19, but the total reads 8,283.94.
```

## What the system concluded

```
Decision: REVIEW (authenticity 0.45, 2 flags from 11 checks).
  [high  ] total_math (arithmetic, weight 0.55): Subtotal 4,383.04 + tax 219.15 = 4,602.19, but the total reads 8,283.94.
  [info  ] ela_outlier (forensic, weight 0.00): A localised region re-compresses 5.9x differently from the rest of the page. Recorded for analysis only: on this corpus the signal did not separate tampered from genuine pages, and it does not affect the decision.
```

## Extracted fields

```json
{
  "invoice_no": "BILL-2024-1698",
  "issue_date": "2024-05-15",
  "due_date": "2024-06-14",
  "vendor_name": "Orchard Lane Catering",
  "buyer_name": "Corvus Analytics",
  "currency": "GBP",
  "subtotal": 4383.04,
  "tax": 219.15,
  "total": 8283.94,
  "tax_id": null
}
```

The printed subtotal and tax do not reach the printed total, and that single
arithmetic contradiction is enough. No pixel forensic was needed, and none of
them voted (ADR-0006).