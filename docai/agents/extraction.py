"""Extraction agent - OCR text and layout to typed fields.

Two interchangeable back ends behind one interface: an LLM structured-output
call when a key is configured, and the deterministic layout parser otherwise.
The LLM path validates into the same pydantic models, so a malformed or
hallucinated response fails loudly here rather than corrupting the validation
stage. If it does fail, we fall back to the parser rather than returning
nothing.
"""
from __future__ import annotations

import time

from docai.llm import layout_parser
from docai.llm.providers import LLMProvider, select
from docai.schemas import (
    DocType,
    Extraction,
    FormFields,
    IDCardFields,
    InvoiceFields,
    LineItem,
    OCRResult,
    Script,
)


def _coerce_number(value):
    if value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return layout_parser.parse_money(value)
    return None


def _invoice_from_dict(data: dict) -> InvoiceFields:
    items = []
    for raw in data.get("line_items") or []:
        if not isinstance(raw, dict):
            continue
        items.append(LineItem(
            description=raw.get("description"),
            quantity=_coerce_number(raw.get("quantity")),
            unit_price=_coerce_number(raw.get("unit_price")),
            amount=_coerce_number(raw.get("amount")),
        ))
    return InvoiceFields(
        invoice_no=data.get("invoice_no"),
        issue_date=data.get("issue_date"),
        due_date=data.get("due_date"),
        vendor_name=data.get("vendor_name"),
        buyer_name=data.get("buyer_name"),
        currency=data.get("currency"),
        line_items=items,
        subtotal=_coerce_number(data.get("subtotal")),
        tax=_coerce_number(data.get("tax")),
        total=_coerce_number(data.get("total")),
        tax_id=data.get("tax_id"),
    )


def _extract_with_llm(provider: LLMProvider, ocr: OCRResult, doc_type: DocType) -> Extraction:
    data = provider.extract_json(ocr.text, doc_type)
    ex = Extraction(doc_type=doc_type, method=f"llm:{provider.name}")
    if doc_type is DocType.INVOICE:
        ex.invoice = _invoice_from_dict(data)
    elif doc_type is DocType.ID_CARD:
        ex.id_card = IDCardFields(**{
            k: v for k, v in data.items() if k in IDCardFields.model_fields
        })
    elif doc_type is DocType.FORM:
        pairs = data.get("pairs") if isinstance(data.get("pairs"), dict) else data
        ex.form = FormFields(pairs={str(k): str(v) for k, v in pairs.items() if v is not None})
    return ex


def run(
    ocr: OCRResult,
    script: Script,
    doc_type: DocType | None = None,
    prefer_llm: bool = True,
) -> Extraction:
    start = time.perf_counter()
    resolved = doc_type or layout_parser.classify(ocr)

    provider = select() if prefer_llm else None
    if provider is not None:
        try:
            ex = _extract_with_llm(provider, ocr, resolved)
            ex.latency_ms = (time.perf_counter() - start) * 1000
            return ex
        except Exception as exc:
            # Network blip, quota, or a response that will not validate. The
            # deterministic path is always there, so degrade instead of failing.
            ex = layout_parser.extract(ocr, resolved, script)
            ex.method = f"layout-parser (llm fallback: {type(exc).__name__})"
            ex.latency_ms = (time.perf_counter() - start) * 1000
            return ex

    ex = layout_parser.extract(ocr, resolved, script)
    ex.latency_ms = (time.perf_counter() - start) * 1000
    return ex
