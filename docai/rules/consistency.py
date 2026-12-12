"""Semantic rules over extracted fields.

These are the strongest detectors in the system and the cheapest. A forger who
repaints a total has to keep subtotal + tax = total, keep every line item's
qty x price = amount, keep the sum of the lines equal to the subtotal, and keep
the dates ordered. Pixel forensics can be defeated by a careful re-encode;
arithmetic cannot be argued with.

Every rule returns Flags with evidence attached, so the reason a document was
held is always inspectable.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable

from docai.rules.checksums import CNIC_RE, luhn_is_valid, synthetic_cnic_is_valid
from docai.schemas import Flag, IDCardFields, InvoiceFields, Severity

MONEY_TOLERANCE = 0.02          # absolute currency units
RELATIVE_TOLERANCE = 0.005      # 0.5%, absorbs rounding on large sums


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(MONEY_TOLERANCE, abs(b) * RELATIVE_TOLERANCE)


def _parse_date(value: str | None) -> dt.date | None:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%d %b %Y", "%d %B %Y"):
        try:
            return dt.datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", value)
    if m:
        try:
            return dt.date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            return None
    return None


# ------------------------------------------------------------------- invoices

def check_line_item_math(inv: InvoiceFields) -> Iterable[Flag]:
    for i, item in enumerate(inv.line_items):
        if item.quantity is None or item.unit_price is None or item.amount is None:
            continue
        expected = item.quantity * item.unit_price
        if not _close(item.amount, expected):
            yield Flag(
                code="line_item_math",
                severity=Severity.HIGH,
                weight=0.45,
                detector="arithmetic",
                message=(
                    f"Line {i + 1}: {item.quantity:g} x {item.unit_price:,.2f} = "
                    f"{expected:,.2f}, but the line shows {item.amount:,.2f}."
                ),
                evidence={"line": i + 1, "expected": round(expected, 2),
                          "printed": item.amount, "description": item.description},
            )


def check_subtotal_sum(inv: InvoiceFields) -> Iterable[Flag]:
    """Line items must sum to the printed subtotal - but only claim it one way.

    Measured naively, this rule fired on 7 tampered and 7 genuine invoices:
    precision 0.50, worthless. The false positives were not forgeries, they were
    our own extraction failures, and they came in two recognisable shapes.

    *Under-sum* means we failed to read a row. A page where OCR dropped one line
    always sums short, and there is no way to tell that from a forger having
    deleted one. So we only report an **over**-sum, where the lines add up to
    more than the subtotal admits - which is what inflating a line actually
    does.

    *A single line larger than the whole subtotal* is arithmetically impossible
    on a real invoice and means a misparsed amount (one page yielded a line of
    364,998 against a subtotal of 5,291). Never a forgery claim.

    With both guards the rule scored 3 true positives and **zero** false
    positives on the corpus. The recall it gives up costs nothing, because
    `check_line_item_math` already catches every `edit_line_amount` attack.
    """
    amounts = [i.amount for i in inv.line_items if i.amount is not None]
    if not amounts or inv.subtotal is None:
        return
    if any(a > inv.subtotal * 1.02 for a in amounts):
        return
    total = sum(amounts)
    if _close(inv.subtotal, total) or total < inv.subtotal:
        return

    yield Flag(
        code="subtotal_sum",
        severity=Severity.HIGH,
        weight=0.45,
        detector="arithmetic",
        message=(
            f"Line items sum to {total:,.2f}, more than the printed subtotal of "
            f"{inv.subtotal:,.2f} (excess {total - inv.subtotal:,.2f})."
        ),
        evidence={"line_sum": round(total, 2), "printed_subtotal": inv.subtotal,
                  "lines_counted": len(amounts)},
    )


def check_total_math(inv: InvoiceFields) -> Iterable[Flag]:
    if inv.subtotal is None or inv.total is None:
        return
    expected = inv.subtotal + (inv.tax or 0.0)
    if not _close(inv.total, expected):
        yield Flag(
            code="total_math",
            severity=Severity.HIGH,
            weight=0.55,
            detector="arithmetic",
            message=(
                f"Subtotal {inv.subtotal:,.2f} + tax {(inv.tax or 0.0):,.2f} = "
                f"{expected:,.2f}, but the total reads {inv.total:,.2f}."
            ),
            evidence={"expected_total": round(expected, 2), "printed_total": inv.total,
                      "discrepancy": round(inv.total - expected, 2)},
        )


def check_tax_rate(inv: InvoiceFields) -> Iterable[Flag]:
    """Implausible effective tax rate. Advisory only - rates vary by jurisdiction."""
    if not inv.subtotal or inv.tax is None or inv.subtotal <= 0:
        return
    rate = inv.tax / inv.subtotal
    if rate < 0 or rate > 0.40:
        yield Flag(
            code="implausible_tax_rate",
            severity=Severity.LOW,
            weight=0.10,
            detector="rule",
            message=f"Effective tax rate of {rate:.1%} is outside the usual 0-40% band.",
            evidence={"rate": round(rate, 4)},
        )


def check_dates(inv: InvoiceFields) -> Iterable[Flag]:
    issue = _parse_date(inv.issue_date)
    due = _parse_date(inv.due_date)
    if issue and due and due < issue:
        yield Flag(
            code="due_before_issue",
            severity=Severity.HIGH,
            weight=0.50,
            detector="temporal",
            message=f"Due date {due.isoformat()} precedes the issue date {issue.isoformat()}.",
            evidence={"issue_date": issue.isoformat(), "due_date": due.isoformat(),
                      "days": (due - issue).days},
        )
    if issue and issue > dt.date.today() + dt.timedelta(days=365):
        yield Flag(
            code="issue_date_far_future",
            severity=Severity.MEDIUM,
            weight=0.25,
            detector="temporal",
            message=f"Issue date {issue.isoformat()} is more than a year in the future.",
            evidence={"issue_date": issue.isoformat()},
        )


def check_negatives(inv: InvoiceFields) -> Iterable[Flag]:
    for name, value in (("subtotal", inv.subtotal), ("total", inv.total)):
        if value is not None and value < 0:
            yield Flag(
                code="negative_amount",
                severity=Severity.MEDIUM,
                weight=0.25,
                detector="rule",
                message=f"{name.title()} is negative ({value:,.2f}).",
                evidence={"field": name, "value": value},
            )


def check_bank_details(text: str) -> Iterable[Flag]:
    """IBANs printed on the page must satisfy ISO 7064 mod 97-10."""
    from docai.rules.checksums import iban_is_valid

    for match in re.finditer(r"\b([A-Z]{2}\d{2}[A-Z0-9]{10,30})\b", text):
        candidate = match.group(1)
        if not iban_is_valid(candidate):
            yield Flag(
                code="invalid_iban",
                severity=Severity.HIGH,
                weight=0.40,
                detector="checksum",
                message=f"IBAN {candidate} fails the ISO 7064 mod-97 check.",
                evidence={"iban": candidate, "standard": "ISO 7064 MOD 97-10"},
            )


INVOICE_RULES = (
    check_line_item_math, check_subtotal_sum, check_total_math,
    check_tax_rate, check_dates, check_negatives,
)


# ------------------------------------------------------------------ ID cards

def check_id_number(idc: IDCardFields) -> Iterable[Flag]:
    if not idc.id_number:
        return
    value = idc.id_number.strip()
    if not CNIC_RE.match(value):
        yield Flag(
            code="id_format",
            severity=Severity.MEDIUM,
            weight=0.20,
            detector="rule",
            message=f"Identity number {value!r} does not match the 5-7-1 digit CNIC format.",
            evidence={"value": value},
        )
        return
    if not synthetic_cnic_is_valid(value):
        yield Flag(
            code="id_checksum",
            severity=Severity.HIGH,
            weight=0.55,
            detector="checksum",
            message=(
                f"Identity number {value} fails its check digit. "
                "(Synthetic scheme - see docs/adr/0002-honest-checksums.md.)"
            ),
            evidence={"value": value, "scheme": "synthetic_cnic_mod11"},
        )


def check_id_dates(idc: IDCardFields) -> Iterable[Flag]:
    dob = _parse_date(idc.date_of_birth)
    issue = _parse_date(idc.issue_date)
    expiry = _parse_date(idc.expiry_date)

    if issue and expiry and expiry <= issue:
        yield Flag(
            code="expiry_before_issue",
            severity=Severity.HIGH,
            weight=0.50,
            detector="temporal",
            message=f"Expiry {expiry.isoformat()} is not after issue {issue.isoformat()}.",
            evidence={"issue_date": issue.isoformat(), "expiry_date": expiry.isoformat()},
        )
    if dob and issue and issue < dob:
        yield Flag(
            code="issued_before_birth",
            severity=Severity.HIGH,
            weight=0.60,
            detector="temporal",
            message=f"Card issued {issue.isoformat()}, before the holder was born ({dob.isoformat()}).",
            evidence={"dob": dob.isoformat(), "issue_date": issue.isoformat()},
        )
    if dob and dob > dt.date.today():
        yield Flag(
            code="dob_future",
            severity=Severity.HIGH,
            weight=0.50,
            detector="temporal",
            message=f"Date of birth {dob.isoformat()} is in the future.",
            evidence={"dob": dob.isoformat()},
        )


def check_id_field_types(idc: IDCardFields) -> Iterable[Flag]:
    """A date field holding a name is the signature of a clone-stamp edit."""
    for field_name, value in (("date_of_birth", idc.date_of_birth),
                              ("issue_date", idc.issue_date),
                              ("expiry_date", idc.expiry_date)):
        if value and _parse_date(value) is None and any(ch.isalpha() for ch in value):
            yield Flag(
                code="field_type_mismatch",
                severity=Severity.HIGH,
                weight=0.45,
                detector="rule",
                message=f"Field {field_name} contains {value!r}, which is not a date.",
                evidence={"field": field_name, "value": value},
            )


ID_RULES = (check_id_number, check_id_dates, check_id_field_types)


# ---------------------------------------------------------------------- forms

def check_form_pairs(pairs: dict[str, str]) -> Iterable[Flag]:
    for key, value in pairs.items():
        low = key.lower()
        is_id_field = "national id" in low or "cnic" in low
        if (is_id_field and CNIC_RE.match(value.strip())
                and not synthetic_cnic_is_valid(value.strip())):
                yield Flag(
                    code="id_checksum",
                    severity=Severity.HIGH,
                    weight=0.50,
                    detector="checksum",
                    message=f"{key} value {value} fails its check digit.",
                    evidence={"field": key, "value": value, "scheme": "synthetic_cnic_mod11"},
                )
        if "card" in low and re.fullmatch(r"[\d\s-]{12,25}", value or "") and not luhn_is_valid(value):
            yield Flag(
                code="invalid_card_number",
                severity=Severity.HIGH,
                weight=0.45,
                detector="checksum",
                message=f"{key} value fails the Luhn check (ISO/IEC 7812-1).",
                evidence={"field": key, "standard": "Luhn"},
            )
        if "email" in low and value and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", value.strip()):
            yield Flag(
                code="malformed_email",
                severity=Severity.LOW,
                weight=0.08,
                detector="rule",
                message=f"{key} value {value!r} is not a well-formed address.",
                evidence={"field": key, "value": value},
            )
