"""Build the reproducible synthetic corpus.

    python -m docai.data.build_corpus --seed 42

Writes images under corpus/ and one JSON line per document to
corpus/manifest.jsonl containing the ground-truth fields, the ground-truth
text, the capture profile and the tamper label. Everything downstream - OCR
eval, extraction eval, forgery eval - reads only this manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from docai.config import CORPUS
from docai.data import layouts, tamper
from docai.data.canvas import Canvas
from docai.data.degrade import apply_profile, pick_profile
from docai.data.records import form_record, id_card_record, invoice_record

PUBLIC = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _emit(
    canvas: Canvas,
    rec: dict,
    *,
    doc_id: str,
    doc_type: str,
    script: str,
    tier: int,
    template: str,
    rng: random.Random,
    report: tamper.TamperReport | None,
    out_root: Path,
) -> dict:
    gt_text = canvas.ground_truth_text(rtl=script == "arabic")
    profile = pick_profile(rng)
    image, cap = apply_profile(canvas.img, profile, rng)

    rel = Path(f"tier{tier}") / doc_type / f"{doc_id}.jpg"
    path = out_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=cap.get("jpeg_quality", 90), subsampling=1)

    return {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "script": script,
        "tier": tier,
        "template": template,
        "image": rel.as_posix(),
        "sha256": _sha256(path),
        "capture": cap,
        "fields": PUBLIC(rec),
        "text": gt_text,
        "tamper": {
            "label": "tampered" if report else "genuine",
            "kind": report.kind if report else None,
            "description": report.description if report else None,
            "regions": report.regions if report else [],
            "detectable_by": report.detectable_by if report else [],
        },
    }


def build(
    seed: int = 42,
    n_invoices_en: int = 60,
    n_invoices_ur: int = 30,
    n_ids: int = 30,
    n_forms: int = 24,
    tamper_rate: float = 0.35,
    out_root: Path | None = None,
) -> list[dict]:
    out_root = out_root or CORPUS
    rng = random.Random(seed)
    manifest: list[dict] = []
    tpl_names = list(layouts.EN_INVOICE_TEMPLATES)

    for i in range(n_invoices_en):
        rec = invoice_record(rng, "latin")
        name = tpl_names[i % len(tpl_names)]
        c = layouts.EN_INVOICE_TEMPLATES[name](rec, rng)
        report = tamper.apply_random(c, rec, rng, tamper.INVOICE_ATTACKS) if rng.random() < tamper_rate else None
        manifest.append(_emit(c, rec, doc_id=f"en_invoice_{i:04d}", doc_type="invoice",
                              script="latin", tier=1, template=name, rng=rng,
                              report=report, out_root=out_root))

    for i in range(n_ids):
        rec = id_card_record(rng, "latin")
        c = layouts.id_card(rec, rng, "latin")
        report = tamper.apply_random(c, rec, rng, tamper.ID_ATTACKS) if rng.random() < tamper_rate else None
        manifest.append(_emit(c, rec, doc_id=f"en_id_{i:04d}", doc_type="id_card",
                              script="latin", tier=1, template="id_std", rng=rng,
                              report=report, out_root=out_root))

    for i in range(n_forms):
        rec = form_record(rng)
        c = layouts.kv_form(rec, rng)
        report = tamper.apply_random(c, rec, rng, tamper.FORM_ATTACKS) if rng.random() < tamper_rate else None
        manifest.append(_emit(c, rec, doc_id=f"en_form_{i:04d}", doc_type="form",
                              script="latin", tier=1, template="kv_form", rng=rng,
                              report=report, out_root=out_root))

    for i in range(n_invoices_ur):
        rec = invoice_record(rng, "arabic")
        c = layouts.invoice_urdu(rec, rng)
        report = tamper.apply_random(c, rec, rng, tamper.INVOICE_ATTACKS) if rng.random() < tamper_rate else None
        manifest.append(_emit(c, rec, doc_id=f"ur_invoice_{i:04d}", doc_type="invoice",
                              script="arabic", tier=2, template="urdu_naskh", rng=rng,
                              report=report, out_root=out_root))

    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest


def load_manifest(root: Path | None = None) -> list[dict]:
    root = root or CORPUS
    path = root / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build the corpus first: python -m docai.data.build_corpus"
        )
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Build the synthetic document corpus.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--invoices-en", type=int, default=60)
    p.add_argument("--invoices-ur", type=int, default=30)
    p.add_argument("--ids", type=int, default=30)
    p.add_argument("--forms", type=int, default=24)
    p.add_argument("--tamper-rate", type=float, default=0.35)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    rows = build(a.seed, a.invoices_en, a.invoices_ur, a.ids, a.forms, a.tamper_rate, a.out)
    tampered = sum(1 for r in rows if r["tamper"]["label"] == "tampered")
    kinds: dict[str, int] = {}
    for r in rows:
        k = r["tamper"]["kind"]
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    profiles: dict[str, int] = {}
    for r in rows:
        pr = r["capture"]["profile"]
        profiles[pr] = profiles.get(pr, 0) + 1

    print(f"{len(rows)} documents -> {(a.out or CORPUS)}")
    print(f"  tampered : {tampered} ({tampered / max(1, len(rows)):.0%})")
    print(f"  attacks  : {kinds}")
    print(f"  capture  : {profiles}")
    by_tier: dict[int, int] = {}
    for r in rows:
        by_tier[r["tier"]] = by_tier.get(r["tier"], 0) + 1
    print(f"  tiers    : {by_tier}")


if __name__ == "__main__":
    main()
