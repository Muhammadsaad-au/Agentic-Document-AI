"""Evaluation harness.

    python -m eval.harness run       # one full pipeline pass, cached to results/
    python -m eval.harness report    # turn cached runs into markdown tables
    python -m eval.harness sweep     # detector threshold sweep

`run` is the expensive step and is cached per engine, so `report` and `sweep`
are instant and can be re-run while tuning without re-reading 144 pages.

Every number this produces comes from the pipeline actually processing the
corpus. Where a component is unavailable on this machine (no VLM key, no
Tesseract binary), the corresponding row is emitted as `unavailable` rather
than estimated or omitted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from docai.config import CORPUS, RESULTS, capabilities
from docai.data.build_corpus import load_manifest
from docai.graph import process
from docai.ocr.registry import ALL_PROVIDERS, available_engines
from eval.metrics import (
    PRF,
    cer,
    confusion,
    normalise_for_ocr,
    score_fields,
    wer,
)

INVOICE_KEYS = ["invoice_no", "issue_date", "due_date", "vendor_name",
                "buyer_name", "currency", "subtotal", "tax", "total", "tax_id"]
ID_KEYS = ["full_name", "father_name", "id_number", "date_of_birth",
           "issue_date", "expiry_date", "gender"]


# ------------------------------------------------------------------------ run

def run_pipeline(limit: int | None = None, prefer_llm: bool = False,
                 corpus: Path | None = None) -> list[dict]:
    corpus = corpus or CORPUS
    rows = load_manifest(corpus)
    if limit:
        rows = rows[:limit]

    out: list[dict] = []
    started = time.perf_counter()
    for i, row in enumerate(rows, 1):
        path = corpus / row["image"]
        result = process(path, doc_id=row["doc_id"], prefer_llm=prefer_llm)

        ocr_text = normalise_for_ocr(result.ocr.text if result.ocr else "")
        truth_text = normalise_for_ocr(row["text"])

        record = {
            "doc_id": row["doc_id"],
            "tier": row["tier"],
            "script": row["script"],
            "doc_type": row["doc_type"],
            "template": row["template"],
            "capture": row["capture"]["profile"],
            "truth_tampered": row["tamper"]["label"] == "tampered",
            "tamper_kind": row["tamper"]["kind"],
            "engine": result.ocr.engine if result.ocr else "none",
            "ocr_blocks": len(result.ocr.blocks) if result.ocr else 0,
            "ocr_confidence": round(result.ocr.mean_confidence, 4) if result.ocr else 0.0,
            "cer": round(cer(truth_text, ocr_text), 4),
            "wer": round(wer(truth_text, ocr_text), 4),
            "predicted_doc_type": result.doc_type.value,
            "extraction_method": result.extraction.method if result.extraction else "none",
            "extracted": result.extraction.payload() if result.extraction else {},
            "truth_fields": row["fields"],
            "decision": result.decision.value,
            "confidence": result.confidence,
            "authenticity": result.validation.authenticity_score if result.validation else 0.0,
            "flags": [
                {"code": f.code, "severity": f.severity.value, "weight": f.weight,
                 "detector": f.detector, "message": f.message}
                for f in (result.validation.flags if result.validation else [])
            ],
            "metrics": result.validation.metrics if result.validation else {},
            "retries": result.retries,
            "deskew_deg": result.provenance.deskew_deg,
            "latency_ms": round(result.total_latency_ms, 1),
            "errors": result.errors,
        }
        out.append(record)

        elapsed = time.perf_counter() - started
        rate = elapsed / i
        print(f"[{i:3d}/{len(rows)}] {row['doc_id']:18s} {record['engine']:12s} "
              f"cer={record['cer']:.3f} {record['decision']:7s} "
              f"({rate:.1f}s/doc, eta {rate * (len(rows) - i) / 60:.1f}m)", flush=True)
    return out


def ocr_only(engine: str, subset: str = "arabic", corpus: Path | None = None,
             limit: int | None = None, model: str | None = None,
             stop_on_quota: bool = True) -> list[dict]:
    """OCR-only pass for the Tier-2 engine comparison.

    `limit` caps how many documents are read, which matters because the
    metered engines are rationed per day, not per minute: the free tier
    allows 20 requests per day per model, so the 30-document Urdu set does
    not fit in one day on one model.

    `stop_on_quota` abandons the run as soon as a daily quota is exhausted
    rather than grinding through the remaining documents collecting
    identical errors.
    """
    from docai.agents.ingestion import preprocess
    from docai.ocr.registry import build

    corpus = corpus or CORPUS
    provider = build(engine, **({"model": model} if model else {}))
    rows = [r for r in load_manifest(corpus) if r["script"] == subset]
    if limit:
        rows = rows[:limit]
    out = []
    for i, row in enumerate(rows, 1):
        image, _prov = preprocess(corpus / row["image"])
        result = provider.read(image)
        out.append({
            "doc_id": row["doc_id"],
            "engine": result.engine,
            "cer": round(cer(normalise_for_ocr(row["text"]),
                             normalise_for_ocr(result.text)), 4),
            "wer": round(wer(normalise_for_ocr(row["text"]),
                             normalise_for_ocr(result.text)), 4),
            "latency_ms": round(result.latency_ms, 1),
            "error": result.error,
        })
        print(f"  [{i}/{len(rows)}] {row['doc_id']} cer={out[-1]['cer']:.3f}"
              + (f"  ERROR {out[-1]['error'][:70]}" if out[-1]["error"] else ""), flush=True)
        if stop_on_quota and out[-1]["error"] and "daily quota" in str(out[-1]["error"]).lower():
            print("  daily quota exhausted for this model - stopping early so the "
                  "remaining documents are not burned on identical errors.", flush=True)
            break
    return out


# -------------------------------------------------------------------- reports

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def ocr_table(records: list[dict]) -> str:
    lines = ["| Slice | Docs | Engine | CER (mean) | CER (median) | WER (mean) | Mean conf |",
             "|---|---:|---|---:|---:|---:|---:|"]

    def emit(label: str, subset: list[dict]) -> None:
        if not subset:
            return
        engines = sorted({r["engine"] for r in subset})
        lines.append(
            f"| {label} | {len(subset)} | {', '.join(engines)} "
            f"| {_mean([r['cer'] for r in subset]):.4f} "
            f"| {_median([r['cer'] for r in subset]):.4f} "
            f"| {_mean([r['wer'] for r in subset]):.4f} "
            f"| {_mean([r['ocr_confidence'] for r in subset]):.3f} |"
        )

    emit("**Tier 1 (Latin), all**", [r for r in records if r["tier"] == 1])
    for profile in ("clean", "scan", "photo", "fax"):
        emit(f"Tier 1 - {profile} capture",
             [r for r in records if r["tier"] == 1 and r["capture"] == profile])
    for doc_type in ("invoice", "id_card", "form"):
        emit(f"Tier 1 - {doc_type}",
             [r for r in records if r["tier"] == 1 and r["doc_type"] == doc_type])
    emit("**Tier 2 (Urdu/Naskh), all**", [r for r in records if r["tier"] == 2])
    return "\n".join(lines)


def extraction_table(records: list[dict]) -> tuple[str, dict]:
    lines = ["| Document type | Docs | Fields | Precision | Recall | F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    summary: dict[str, dict] = {}

    groups = {
        "invoice (Tier 1)": (
            [r for r in records if r["doc_type"] == "invoice" and r["tier"] == 1], INVOICE_KEYS),
        "id_card (Tier 1)": (
            [r for r in records if r["doc_type"] == "id_card"], ID_KEYS),
        "invoice (Tier 2, Urdu)": (
            [r for r in records if r["doc_type"] == "invoice" and r["tier"] == 2], INVOICE_KEYS),
    }
    for label, (subset, keys) in groups.items():
        total = PRF()
        for r in subset:
            prf, _detail = score_fields(r["extracted"], r["truth_fields"], keys)
            total = total.add(prf)
        if not subset:
            continue
        summary[label] = total.as_dict()
        lines.append(
            f"| {label} | {len(subset)} | {len(keys)} | {total.precision:.3f} "
            f"| {total.recall:.3f} | {total.f1:.3f} |"
        )

    # Per-field detail for invoices, where the interesting variance lives.
    inv = [r for r in records if r["doc_type"] == "invoice" and r["tier"] == 1]
    lines.append("")
    lines.append("Per-field, Tier-1 invoices:")
    lines.append("")
    lines.append("| Field | Precision | Recall | F1 | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    per_field: dict[str, dict] = {}
    for key in INVOICE_KEYS:
        total = PRF()
        for r in inv:
            prf, _d = score_fields(r["extracted"], r["truth_fields"], [key])
            total = total.add(prf)
        per_field[key] = total.as_dict()
        lines.append(f"| {key} | {total.precision:.3f} | {total.recall:.3f} "
                     f"| {total.f1:.3f} | {total.tp + total.fn} |")
    summary["_per_field_invoice_tier1"] = per_field
    return "\n".join(lines), summary


def line_item_table(records: list[dict]) -> str:
    """Line items scored separately - they are the hard part of invoice KIE."""
    exact = matched = predicted_total = truth_total = 0
    for r in records:
        if r["doc_type"] != "invoice":
            continue
        pred = r["extracted"].get("line_items") or []
        truth = r["truth_fields"].get("line_items") or []
        predicted_total += len(pred)
        truth_total += len(truth)
        if len(pred) == len(truth):
            matched += 1
        for p, t in zip(pred, truth, strict=False):   # length mismatch is a reported metric
            if all(
                (p.get(k) is not None and t.get(k) is not None
                 and abs(float(p[k]) - float(t[k])) < 0.005)
                for k in ("quantity", "unit_price", "amount")
            ):
                exact += 1
    invoices = [r for r in records if r["doc_type"] == "invoice"]
    return (
        "| Metric | Value |\n|---|---:|\n"
        f"| Invoices scored | {len(invoices)} |\n"
        f"| Correct line-item count | {matched}/{len(invoices)} "
        f"({matched / max(1, len(invoices)):.1%}) |\n"
        f"| Line items predicted / actual | {predicted_total} / {truth_total} |\n"
        f"| Rows with qty, price and amount all exact | {exact}/{truth_total} "
        f"({exact / max(1, truth_total):.1%}) |"
    )


def forgery_table(records: list[dict]) -> tuple[str, dict]:
    subset = [r for r in records if r["tier"] == 1]      # Tier 2 reported separately
    pairs = [(r["decision"] != "accept", r["truth_tampered"]) for r in subset]
    overall = confusion(pairs)

    lines = ["Flagged = pipeline decision is `review` or `reject`.", "",
             "| Metric | Value |", "|---|---:|"]
    for key, value in overall.as_dict().items():
        lines.append(f"| {key} | {value} |")

    lines += ["", "Recall by attack type (Tier 1):", "",
              "| Attack | Detected | Total | Recall |", "|---|---:|---:|---:|"]
    kinds = sorted({r["tamper_kind"] for r in subset if r["tamper_kind"]})
    by_kind: dict[str, dict] = {}
    for kind in kinds:
        hits = [r for r in subset if r["tamper_kind"] == kind]
        caught = sum(1 for r in hits if r["decision"] != "accept")
        by_kind[kind] = {"detected": caught, "total": len(hits),
                         "recall": round(caught / len(hits), 4)}
        lines.append(f"| {kind} | {caught} | {len(hits)} | {caught / len(hits):.1%} |")

    # Which detector actually fired - the transparency claim has to be checkable.
    lines += ["", "Flag frequency on tampered vs genuine documents (Tier 1):", "",
              "| Flag | Detector | On tampered | On genuine |", "|---|---|---:|---:|"]
    codes: dict[str, str] = {}
    for r in subset:
        for f in r["flags"]:
            codes[f["code"]] = f["detector"]
    flag_stats: dict[str, dict] = {}
    for code, detector in sorted(codes.items()):
        on_t = sum(1 for r in subset if r["truth_tampered"]
                   and any(f["code"] == code for f in r["flags"]))
        on_g = sum(1 for r in subset if not r["truth_tampered"]
                   and any(f["code"] == code for f in r["flags"]))
        flag_stats[code] = {"detector": detector, "on_tampered": on_t, "on_genuine": on_g}
        lines.append(f"| `{code}` | {detector} | {on_t} | {on_g} |")

    return "\n".join(lines), {"overall": overall.as_dict(), "by_attack": by_kind,
                              "flags": flag_stats}


def tier2_table(records: list[dict], extra_runs: dict[str, list[dict]]) -> str:
    caps = capabilities()
    avail = available_engines()
    ur = [r for r in records if r["tier"] == 2]

    lines = ["| Engine | Type | Status | CER | WER | Median latency |",
             "|---|---|---|---|---|---|"]

    if ur:
        engines = sorted({r["engine"] for r in ur})
        lines.append(
            f"| {', '.join(engines)} | local ONNX (Latin/Chinese models) | ran "
            f"| {_mean([r['cer'] for r in ur]):.4f} | {_mean([r['wer'] for r in ur]):.4f} "
            f"| {_median([r['latency_ms'] for r in ur]):.0f} ms |"
        )
    for name, rows in extra_runs.items():
        ok = [r for r in rows if not r.get("error")]
        if not ok:
            lines.append(f"| {name} | - | all calls failed | - | - | - |")
            continue
        lines.append(
            f"| {name} | cloud VLM | ran | {_mean([r['cer'] for r in ok]):.4f} "
            f"| {_mean([r['wer'] for r in ok]):.4f} "
            f"| {_median([r['latency_ms'] for r in ok]):.0f} ms |"
        )

    for name, cls in ALL_PROVIDERS.items():
        if name in extra_runs or (ur and any(r["engine"].startswith(name) for r in ur)):
            continue
        if not avail.get(name):
            why = ("no API key configured" if cls.metered
                   else "binary not installed on this machine")
            lines.append(f"| {name} | {'cloud VLM' if cls.metered else 'local'} "
                         f"| **unavailable** ({why}) | - | - | - |")

    lines.append("")
    lines.append("Environment notes at the time of this run:")
    for note in caps.notes:
        lines.append(f"- {note}")
    return "\n".join(lines)


def sweep_table(records: list[dict]) -> str:
    """How separable are the raw forensic signals, independent of the weights?"""
    subset = [r for r in records if r["tier"] == 1 and r["metrics"]]
    lines = ["| Signal | Genuine (median) | Tampered (median) | Best F1 | At threshold |",
             "|---|---:|---:|---:|---:|"]
    for signal in ("ela_peak_ratio", "noise_peak_z", "copymove_blocks"):
        gen = [r["metrics"].get(signal, 0.0) for r in subset if not r["truth_tampered"]]
        tam = [r["metrics"].get(signal, 0.0) for r in subset if r["truth_tampered"]]
        if not gen or not tam:
            continue
        best_f1, best_t = 0.0, 0.0
        candidates = sorted(set(gen + tam))
        for t in candidates:
            c = confusion([(r["metrics"].get(signal, 0.0) >= t, r["truth_tampered"])
                           for r in subset])
            if c.f1 > best_f1:
                best_f1, best_t = c.f1, t
        lines.append(f"| `{signal}` | {_median(gen):.3f} | {_median(tam):.3f} "
                     f"| {best_f1:.3f} | {best_t:.3f} |")
    lines.append("")
    lines.append(
        "Best-F1 thresholds are the *ceiling* each signal could reach on this corpus "
        "if tuned directly against the labels. The shipped weights are deliberately "
        "more conservative, since a detector tuned to its own test set is not a "
        "detector that generalises."
    )
    return "\n".join(lines)


# --------------------------------------------------------------------- driver

def write_report(records: list[dict], extra_runs: dict[str, list[dict]]) -> str:
    caps = capabilities()
    tier1 = [r for r in records if r["tier"] == 1]
    extraction_md, extraction_json = extraction_table(records)
    forgery_md, forgery_json = forgery_table(records)

    doc_type_correct = sum(
        1 for r in records if r["predicted_doc_type"] == r["doc_type"])

    report = f"""# Evaluation Results

Generated by `python -m eval.harness run && python -m eval.harness report`.
Corpus: {len(records)} documents, seed 42, built by `python -m docai.data.build_corpus`.

Every figure below was produced by running the pipeline over the corpus on this
machine. Components that were not available are reported as unavailable rather
than estimated.

**Active configuration**
- OCR engines available: {', '.join(k for k, v in available_engines().items() if v) or 'none'}
- LLM extraction: {'enabled' if (caps.llm_groq or caps.llm_gemini) else 'not configured - deterministic layout parser used'}
- Extraction method used: {', '.join(sorted({r['extraction_method'] for r in records}))}

---

## 1. Document type classification

{doc_type_correct}/{len(records)} correct ({doc_type_correct / max(1, len(records)):.1%}).

## 2. OCR quality (CER / WER)

{ocr_table(records)}

CER is computed against the exact strings used to render each page, in the same
reading order the pipeline reconstructs, after Unicode NFKC normalisation and
whitespace collapsing. No punctuation or case stripping.

## 3. Extraction quality

{extraction_md}

### Line items

{line_item_table(records)}

## 4. Forgery and anomaly detection

{forgery_md}

### Raw signal separability

{sweep_table(records)}

## 5. Tier 2 - Urdu OCR engine comparison

{tier2_table(records, extra_runs)}

## 6. Throughput

| Metric | Value |
|---|---:|
| Documents processed | {len(records)} |
| Median latency per document | {_median([r['latency_ms'] for r in records]) / 1000:.2f} s |
| Mean latency per document | {_mean([r['latency_ms'] for r in records]) / 1000:.2f} s |
| Documents that triggered an OCR retry | {sum(1 for r in records if r['retries'] > 0)} |
| Documents escalated to human review | {sum(1 for r in records if r['decision'] != 'accept')} |
| Tier-1 documents auto-accepted | {sum(1 for r in tier1 if r['decision'] == 'accept')}/{len(tier1)} |
"""
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Document AI evaluation harness")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run the pipeline over the corpus")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--llm", action="store_true", help="use LLM extraction if a key is set")
    r.add_argument("--out", type=Path, default=RESULTS / "run.jsonl")

    o = sub.add_parser("ocr-only", help="OCR-only pass with one engine (Tier-2 comparison)")
    o.add_argument("engine")
    o.add_argument("--subset", default="arabic")
    o.add_argument("--limit", type=int, default=None,
                   help="cap documents read; free tier allows 20 requests/day/model")
    o.add_argument("--model", default=None,
                   help="override the provider model, e.g. gemini-3.6-flash")

    sub.add_parser("report", help="build results/RESULTS.md from cached runs")
    sub.add_parser("sweep", help="print the detector threshold sweep")

    a = p.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    if a.command == "run":
        records = run_pipeline(a.limit, prefer_llm=a.llm)
        a.out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
        print(f"\nwrote {len(records)} records -> {a.out}")
        return

    if a.command == "ocr-only":
        records = ocr_only(a.engine, a.subset, limit=a.limit, model=a.model)
        tag = (a.model or a.engine).replace(':', '_')
        out = RESULTS / f"ocr_{tag}.jsonl"
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records),
                       encoding="utf-8")
        print(f"wrote {out}")
        return

    run_path = RESULTS / "run.jsonl"
    if not run_path.exists():
        raise SystemExit("no cached run; execute `python -m eval.harness run` first")
    records = [json.loads(line) for line in run_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]

    if a.command == "sweep":
        print(sweep_table(records))
        return

    extra: dict[str, list[dict]] = {}
    for extra_path in RESULTS.glob("ocr_*.jsonl"):
        name = extra_path.stem.replace("ocr_", "")
        extra[name] = [json.loads(x) for x in
                       extra_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    report = write_report(records, extra)
    (RESULTS / "RESULTS.md").write_text(report, encoding="utf-8")

    _md, extraction_json = extraction_table(records)
    _md2, forgery_json = forgery_table(records)
    (RESULTS / "summary.json").write_text(json.dumps({
        "documents": len(records),
        "ocr": {
            "tier1_cer_mean": round(_mean([r["cer"] for r in records if r["tier"] == 1]), 4),
            "tier2_cer_mean": round(_mean([r["cer"] for r in records if r["tier"] == 2]), 4),
        },
        "extraction": extraction_json,
        "forgery": forgery_json,
        "capabilities": capabilities().as_dict(),
    }, indent=2), encoding="utf-8")
    print(f"wrote {RESULTS / 'RESULTS.md'} and {RESULTS / 'summary.json'}")


if __name__ == "__main__":
    main()
