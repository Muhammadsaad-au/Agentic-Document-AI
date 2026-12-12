"""Semantic rules and the decision engine."""
from __future__ import annotations

from docai.rules import consistency, engine
from docai.schemas import (
    Decision,
    Flag,
    IDCardFields,
    InvoiceFields,
    LineItem,
    Severity,
)


def clean_invoice() -> InvoiceFields:
    return InvoiceFields(
        invoice_no="INV-2024-0001",
        issue_date="2024-03-01",
        due_date="2024-03-31",
        line_items=[
            LineItem(description="Widget", quantity=3, unit_price=10.0, amount=30.0),
            LineItem(description="Gadget", quantity=2, unit_price=25.5, amount=51.0),
        ],
        subtotal=81.0, tax=16.2, total=97.2,
    )


def codes(flags) -> set[str]:
    return {f.code for f in flags}


def test_clean_invoice_raises_nothing():
    inv = clean_invoice()
    found = set()
    for rule in consistency.INVOICE_RULES:
        found |= codes(rule(inv))
    assert found == set()


def test_inflated_total_is_caught():
    inv = clean_invoice()
    inv.total = 250.0
    assert "total_math" in codes(consistency.check_total_math(inv))


def test_edited_line_amount_breaks_two_independent_rules():
    inv = clean_invoice()
    inv.line_items[0].amount = 60.0        # was 30.00; lines now sum to 111 vs subtotal 81
    # qty x price no longer equals the line, and the lines now over-sum the
    # subtotal. Two separate detectors, which is what makes the signal robust.
    assert "line_item_math" in codes(consistency.check_line_item_math(inv))
    assert "subtotal_sum" in codes(consistency.check_subtotal_sum(inv))


def test_subtotal_sum_ignores_an_under_sum():
    """Missing rows are our failure to read, not evidence of a forgery.

    Under-summing is what a page looks like when OCR dropped a line, and it is
    indistinguishable from a deleted one. Reporting it cost this rule half its
    precision on the corpus.
    """
    inv = clean_invoice()
    inv.line_items.pop()                   # lose a row, as bad OCR would
    assert codes(consistency.check_subtotal_sum(inv)) == set()


def test_subtotal_sum_ignores_an_impossible_line():
    """A single line exceeding the whole subtotal is a misparse, not a forgery."""
    inv = clean_invoice()
    inv.line_items[0].amount = 364998.34   # a real misparse from the corpus
    assert codes(consistency.check_subtotal_sum(inv)) == set()


def test_line_item_math_still_catches_the_impossible_line():
    """The conservative subtotal guard costs no coverage, because this rule holds."""
    inv = clean_invoice()
    inv.line_items[0].amount = 364998.34
    assert "line_item_math" in codes(consistency.check_line_item_math(inv))


def test_rounding_within_tolerance_is_not_flagged():
    inv = clean_invoice()
    inv.total = 97.21          # one cent of rounding
    assert codes(consistency.check_total_math(inv)) == set()


def test_due_before_issue():
    inv = clean_invoice()
    inv.due_date = "2024-02-01"
    assert "due_before_issue" in codes(consistency.check_dates(inv))


def test_date_formats_are_understood():
    inv = clean_invoice()
    inv.issue_date, inv.due_date = "01/03/2024", "31/03/2024"
    assert codes(consistency.check_dates(inv)) == set()


def test_invalid_iban_in_page_text():
    text = "Remit to GB29NWBK60161331926810 within 30 days."
    assert "invalid_iban" in codes(consistency.check_bank_details(text))


def test_valid_iban_in_page_text_is_silent():
    text = "Remit to GB29NWBK60161331926819 within 30 days."
    assert codes(consistency.check_bank_details(text)) == set()


def test_id_checksum_and_field_type():
    idc = IDCardFields(id_number="35101-2345678-0")     # wrong check digit
    assert "id_checksum" in codes(consistency.check_id_number(idc))

    idc2 = IDCardFields(date_of_birth="Elena Kovacs")   # clone-stamp signature
    assert "field_type_mismatch" in codes(consistency.check_id_field_types(idc2))


def test_engine_combines_weights_as_noisy_or():
    flags = [
        Flag(code="a", severity=Severity.MEDIUM, weight=0.5, message=""),
        Flag(code="b", severity=Severity.MEDIUM, weight=0.5, message=""),
    ]
    assert engine.combine(flags) == 0.25


def test_engine_no_flags_is_full_confidence():
    assert engine.combine([]) == 1.0


def test_single_weak_signal_cannot_reject():
    flags = [Flag(code="ela_outlier", severity=Severity.MEDIUM, weight=0.22, message="")]
    v = engine.summarise(flags, ["ela"])
    assert v.decision is not Decision.REJECT


def test_two_high_severity_flags_force_reject():
    flags = [
        Flag(code="total_math", severity=Severity.HIGH, weight=0.55, message=""),
        Flag(code="subtotal_sum", severity=Severity.HIGH, weight=0.45, message=""),
    ]
    assert engine.summarise(flags, []).decision is Decision.REJECT


def test_advisory_flags_do_not_hold_a_document():
    flags = [Flag(code="low_ocr_confidence", severity=Severity.HIGH, weight=0.0, message="")]
    v = engine.summarise(flags, [])
    assert v.authenticity_score == 1.0
    assert v.decision is Decision.ACCEPT


def test_explanation_names_every_flag():
    inv = clean_invoice()
    inv.total = 999.0
    flags = list(consistency.check_total_math(inv))
    text = engine.explain(engine.summarise(flags, ["check_total_math"]))
    assert "total_math" in text and "999" in text
