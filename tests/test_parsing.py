"""Layout parser primitives, script detection and reading order."""
from __future__ import annotations

import pytest

from docai.llm.layout_parser import (
    Page,
    _is_labelish,
    _key,
    classify,
    parse_date,
    parse_money,
)
from docai.schemas import DocType, OCRResult, Script, TextBlock
from docai.scriptid import detect_from_text, script_ratios


def block(text, x0, y0, x1, y1, conf=0.99):
    return TextBlock(text=text, confidence=conf, box=(x0, y0, x1, y1))


# ------------------------------------------------------------------- tokens

@pytest.mark.parametrize("text,expected", [
    ("£1,284.50", 1284.50),
    ("1,284.50", 1284.50),
    ("Rs 12,450", 12450.0),
    ("-45.00", -45.00),
    ("1.234,56", 1234.56),      # European grouping
    ("108.07", 108.07),
])
def test_parse_money(text, expected):
    assert parse_money(text) == pytest.approx(expected)


def test_parse_money_skips_percentages():
    # "Tax 20%" is a rate. Binding it as an amount once made subtotal = 20.0.
    assert parse_money("Tax 20%") is None
    assert parse_money("Tax 20% 173.42") == pytest.approx(173.42)


def test_parse_money_returns_none_for_prose():
    assert parse_money("Consulting retainer") is None


@pytest.mark.parametrize("text,expected", [
    ("2024-03-14", "2024-03-14"),
    ("14/03/2024", "2024-03-14"),
    ("Issue Date: 2025-08-20", "2025-08-20"),
    ("03/14/2024", "2024-03-14"),      # unambiguous US ordering
])
def test_parse_date(text, expected):
    assert parse_date(text) == expected


def test_parse_date_rejects_non_dates():
    assert parse_date("Elena Kovacs") is None
    assert parse_date("2024-13-45") is None


def test_key_preserves_non_latin_scripts():
    # Stripping to [a-z0-9] collapsed Urdu labels to "", and startswith("")
    # matches everything - this is a regression guard for that bug.
    assert _key("کل رقم") != ""
    assert _key("Invoice No:") == "invoiceno"


def test_labelish_recognises_headings():
    assert _is_labelish("Invoice No:")
    assert _is_labelish("BILLED TO")
    assert not _is_labelish("Acme Industrial Supply")


# ------------------------------------------------------------------ geometry

def test_reading_order_groups_rows_then_orders_by_x():
    ocr = OCRResult(engine="t", blocks=[
        block("B", 200, 10, 260, 40),
        block("A", 10, 12, 80, 42),
        block("C", 10, 90, 80, 120),
    ])
    assert ocr.text == "A B\nC"


def test_row_grouping_tolerates_skew():
    """A skewed table row must stay one row."""
    ocr = OCRResult(engine="t", blocks=[
        block("Description", 10, 100, 300, 130),
        block("12", 700, 118, 740, 148),      # 18px lower: ~1.5 degrees of skew
        block("99.00", 1000, 132, 1100, 162),
    ])
    page = Page(ocr)
    assert len(page.rows) == 1, [[b.text for b in r] for r in page.rows]


def test_value_lookup_prefers_same_row_then_below():
    ocr = OCRResult(engine="t", blocks=[
        block("Invoice No:", 900, 100, 1000, 130),
        block("INV-2024-0031", 1020, 100, 1200, 130),
        block("BILL TO", 90, 300, 180, 330),
        block("Halcyon Media Group", 90, 340, 340, 372),
    ])
    page = Page(ocr)
    label = page.find_labels(("invoice no",))[0]
    assert page.value_for(label) == "INV-2024-0031"

    bill = page.find_labels(("bill to",))[0]
    assert page.value_for(bill) == "Halcyon Media Group"


def test_find_labels_orders_specific_patterns_first():
    ocr = OCRResult(engine="t", blocks=[
        block("INVOICE", 90, 40, 300, 100),
        block("Invoice No:", 900, 150, 1000, 180),
        block("INV-1", 1020, 150, 1100, 180),
    ])
    page = Page(ocr)
    labels = page.find_labels(("invoice no", "invoice"))
    assert labels[0].text == "Invoice No:"


# ------------------------------------------------------------- script id

def test_script_ratios_and_detection():
    assert detect_from_text("Invoice total due today please")[0] is Script.LATIN
    assert detect_from_text("کل رقم اور تاریخ کی تفصیل درج ہے")[0] is Script.ARABIC


def test_mixed_script_detected():
    text = "رسید نمبر Invoice Number کل رقم Total Amount خریدار Buyer"
    assert detect_from_text(text)[0] is Script.MIXED


def test_short_text_is_unknown():
    assert detect_from_text("ab")[0] is Script.UNKNOWN


def test_digits_do_not_count_as_letters():
    assert script_ratios("12345 67890")["letters"] == 0


# ------------------------------------------------------------ classification

def test_classify_invoice_and_id():
    inv = OCRResult(engine="t", blocks=[block("INVOICE", 0, 0, 100, 30),
                                        block("AMOUNT DUE", 0, 40, 100, 70)])
    assert classify(inv) is DocType.INVOICE

    idc = OCRResult(engine="t", blocks=[block("NATIONAL IDENTITY CARD", 0, 0, 300, 30),
                                        block("35101-2345678-9", 0, 40, 200, 70)])
    assert classify(idc) is DocType.ID_CARD
