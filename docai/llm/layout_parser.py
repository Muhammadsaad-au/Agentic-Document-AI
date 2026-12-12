"""Deterministic, layout-aware field extraction.

This is the fallback that runs when no LLM key is configured - and it is also
the control the LLM extractor is measured against, so it has to be a real
attempt rather than a stub.

It works on OCR *geometry*, not just the concatenated text. For a label like
"Invoice No" it looks for the value in the places a human would: immediately to
the right on the same visual row, then directly beneath, then at the far right
edge of the same row (the common right-aligned-value layout). Direction flips
for right-to-left pages.

Line items are recovered by locating a table header, taking its column x
positions as anchors, and snapping each subsequent row's cells to the nearest
column.
"""
from __future__ import annotations

import re
import unicodedata

from docai.schemas import (
    DocType,
    Extraction,
    FormFields,
    IDCardFields,
    InvoiceFields,
    LineItem,
    OCRResult,
    Script,
    TextBlock,
)

# --------------------------------------------------------------------- tokens

_CURRENCY = r"[$£€₨]|Rs\.?|PKR|GBP|USD|EUR"
_NUM = re.compile(
    rf"(?:{_CURRENCY})?\s*-?\d(?:[\d,.٫٬]*\d)?"
)
_DATE_PATTERNS = (
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b"),
)
#: Minimum vertical overlap for two blocks to count as the same visual row.
#: Adjacent rows in every template we handle have *zero* overlap (line pitch
#: exceeds glyph height), so a low threshold costs nothing and buys tolerance
#: for the residual skew deskew leaves behind.
ROW_OVERLAP_MIN = 0.30

_CNIC = re.compile(r"\b\d{5}\s*-\s*\d{7}\s*-\s*\d\b")
#: "1.234,56" - dot-grouped with a comma decimal. Unambiguously European.
_EURO_GROUPED = re.compile(r"-?\d{1,3}(?:\.\d{3})+,\d{1,2}")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    """Comparison key: letters and digits of *any* script, lowercased.

    Restricting this to [a-z0-9] silently collapsed every Urdu label to the
    empty string, and `"anything".startswith("")` is True - so a single Urdu
    variant in a pattern list matched every block on the page.
    """
    return "".join(ch for ch in _norm(s).lower() if ch.isalnum())


def parse_money(text: str) -> float | None:
    text = text.replace(" ", " ")
    m = None
    for candidate in _NUM.finditer(text):
        # "Tax 20%" is a rate, not an amount. Without this guard a merged
        # "Subtotal / Tax 20%" row binds subtotal to 20.0.
        if text[candidate.end():candidate.end() + 1] == "%":
            continue
        m = candidate
        break
    if not m:
        return None
    raw = re.sub(rf"{_CURRENCY}", "", m.group(0)).strip()
    raw = raw.replace("٬", ",").replace("٫", ".")

    # Separator conventions. Only the unambiguous European form is special-
    # cased: "1.234,56" cannot be Anglo, whereas a bare "1.234" genuinely could
    # be either one thousand two hundred or one-point-two-three-four, so it is
    # left to the Anglo reading rather than guessed at.
    if _EURO_GROUPED.fullmatch(raw):
        raw = raw.replace(".", "").replace(",", ".")
    elif "," in raw and "." in raw:
        raw = raw.replace(",", "")
    elif raw.count(",") == 1 and len(raw.split(",")[-1]) == 2:
        raw = raw.replace(",", ".")
    else:
        raw = raw.replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def parse_date(text: str) -> str | None:
    t = _norm(text)
    m = _DATE_PATTERNS[0].search(t)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _DATE_PATTERNS[1].search(t)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        d, mo = (a, b) if a > 12 or b <= 12 else (b, a)
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


# ------------------------------------------------------------------- geometry

class Page:
    """Blocks plus the row grouping and neighbour queries the parser needs."""

    def __init__(self, ocr: OCRResult, rtl: bool = False) -> None:
        self.blocks = [b for b in ocr.blocks if b.text.strip()]
        self.rtl = rtl
        heights = [max(1, b.box[3] - b.box[1]) for b in self.blocks] or [12]
        self.line_h = sum(heights) / len(heights)
        self.rows = self._group_rows()

    def _group_rows(self) -> list[list[TextBlock]]:
        """Group by vertical overlap against the horizontally-nearest member.

        Centre-distance grouping breaks on skewed captures: across a 1000px
        page a 2.5 degree rotation moves the right-hand cells ~45px down from
        the left-hand ones, splitting one table row into two. Overlap against
        the nearest neighbour tolerates that; the ingestion agent's deskew
        removes most of it before we get here.
        """
        rows: list[list[TextBlock]] = []
        for b in sorted(self.blocks, key=lambda b: (b.box[1], b.box[0])):
            bh = max(1, b.box[3] - b.box[1])
            placed = False
            for r in rows:
                near = min(r, key=lambda o: abs(o.cx - b.cx))
                overlap = min(near.box[3], b.box[3]) - max(near.box[1], b.box[1])
                span = min(bh, max(1, near.box[3] - near.box[1]))
                if overlap / span >= ROW_OVERLAP_MIN:
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])
        for r in rows:
            r.sort(key=lambda b: b.box[0])
        rows.sort(key=lambda r: min(b.box[1] for b in r))
        return rows

    def row_of(self, block: TextBlock) -> list[TextBlock]:
        for r in self.rows:
            if any(b is block for b in r):
                return r
        return [block]

    def find_labels(self, patterns: tuple[str, ...]) -> list[TextBlock]:
        """All plausible label blocks, best first.

        Ordered by how specific the matched pattern is (patterns are listed
        most-specific-first), then by whether it was a prefix or a substring
        match. Callers walk the list until one yields a usable value, which is
        what stops "VAT-732719211" from being mistaken for the tax *amount*
        label just because both start with "vat".
        """
        scored: list[tuple[int, int, float, TextBlock]] = []
        for pi, pattern in enumerate(patterns):
            k = _key(pattern)
            if not k:
                continue
            for b in self.blocks:
                bk = _key(b.text)
                if bk.startswith(k):
                    scored.append((pi, 0, b.box[1], b))
                elif len(k) >= 4 and k in bk:
                    scored.append((pi, 1, b.box[1], b))
        scored.sort(key=lambda t: (t[0], t[1], t[2]))
        out: list[TextBlock] = []
        for *_rest, b in scored:
            if not any(b is seen for seen in out):
                out.append(b)
        return out

    def candidate_values(self, label: TextBlock) -> list[str]:
        """Every place a value for this label could reasonably live, in order."""
        out: list[str] = []

        # 1. Same block: "Invoice No: INV-2024-0031".
        tail = re.split(r"[:：]", label.text, maxsplit=1)
        if len(tail) == 2 and tail[1].strip():
            out.append(_norm(tail[1]))

        # 2. Along the row, reading outward from the label.
        row = self.row_of(label)
        idx = next((i for i, b in enumerate(row) if b is label), -1)
        if idx >= 0:
            neighbours = list(reversed(row[:idx])) if self.rtl else row[idx + 1:]
            out.extend(_norm(nb.text) for nb in neighbours if nb.text.strip(": "))

        # 3. Directly beneath - the stacked "BILL TO" / value arrangement.
        lx0, _ly0, lx1, ly1 = label.box
        below = [
            b for b in self.blocks
            if b is not label
            and ly1 - 2 <= b.box[1] <= ly1 + self.line_h * 2.4
            and b.box[0] < lx1 + 60 and b.box[2] > lx0 - 60
        ]
        out.extend(_norm(b.text) for b in sorted(below, key=lambda b: b.box[1]))

        seen: set[str] = set()
        return [v for v in out if v and not (v in seen or seen.add(v))]

    def value_for(self, label: TextBlock) -> str | None:
        values = self.candidate_values(label)
        return values[0] if values else None


# ------------------------------------------------------------------- invoices

_INVOICE_LABELS: dict[str, tuple[str, ...]] = {
    "invoice_no": ("invoice no", "invoice number", "invoice #", "invoice", "bill no",
                   "رسید نمبر"),
    "issue_date": ("issue date", "issued", "date of issue", "date", "تاریخ"),
    "due_date": ("due date", "due", "payment due", "آخری تاریخ"),
    "buyer_name": ("bill to", "billed to", "customer", "sold to", "خریدار"),
    "subtotal": ("subtotal", "sub total", "net total", "میزان"),
    "tax": ("tax", "vat", "gst", "sales tax", "ٹیکس"),
    "total": ("total due", "amount due", "grand total", "total", "کل رقم"),
    "currency": ("currency", "روپے"),
    "tax_id": ("vat", "ntn", "tax id", "tax no", "ٹیکس نمبر"),
}

_HEADER_TOKENS = {
    "description": ("description", "item", "particulars", "details", "تفصیل"),
    "quantity": ("qty", "quantity", "units", "تعداد"),
    "unit_price": ("unit price", "rate", "price", "unit", "فی یونٹ"),
    "amount": ("amount", "total", "line total", "رقم"),
}

_TOTAL_WORDS = {"subtotal", "subtotals", "total", "totaldue", "amountdue", "grandtotal",
                "tax", "vat", "nettotal", "میزان", "کلرقم", "ٹیکس"}


#: Every label token the parser knows, used to reject a "value" that is really
#: the next column's heading (the BILLED TO / LOCATION grid problem).
def _all_label_keys() -> frozenset[str]:
    keys = set()
    for variants in list(_INVOICE_LABELS.values()) + list(_ID_LABELS.values()):
        keys.update(_key(v) for v in variants if _key(v))
    for variants in _HEADER_TOKENS.values():
        keys.update(_key(v) for v in variants if _key(v))
    keys.update({"billto", "billedto", "location", "soldto", "signature", "remitto"})
    return frozenset(keys)


_LABEL_KEYS = None


def _is_labelish(text: str) -> bool:
    global _LABEL_KEYS
    if _LABEL_KEYS is None:
        _LABEL_KEYS = _all_label_keys()
    return _key(text) in _LABEL_KEYS


def _find_table_header(page: Page) -> tuple[int, dict[str, float]] | None:
    for ri, row in enumerate(page.rows):
        found: dict[str, float] = {}
        for b in row:
            bk = _key(b.text)
            if not bk:
                continue
            for col, variants in _HEADER_TOKENS.items():
                if col in found:
                    continue
                # An empty key here would match every block via startswith("").
                if any(bk.startswith(k) for k in (_key(v) for v in variants) if k):
                    found[col] = b.cx
        if "amount" in found and len(found) >= 3 and len(set(found.values())) >= 3:
            return ri, found
    return None


def _extract_line_items(page: Page) -> list[LineItem]:
    header = _find_table_header(page)
    if header is None:
        return []
    start, cols = header
    amount_x = cols["amount"]
    desc_x = cols.get("description", 0.0)
    # How far a cell may sit from its column anchor and still belong to it.
    # Without a ceiling, a row where OCR dropped the quantity snaps the unit
    # price into the quantity slot purely because nothing closer exists.
    xs = sorted(cols.values())
    gap = min((b - a for a, b in zip(xs, xs[1:], strict=False)), default=200.0)
    max_snap = max(40.0, gap * 0.45)

    items: list[LineItem] = []
    for row in page.rows[start + 1:]:
        texts = [_key(b.text) for b in row]
        if any(t in _TOTAL_WORDS for t in texts):
            break                                  # totals block: table is over
        amount_block = min(row, key=lambda b: abs(b.cx - amount_x))
        amount = parse_money(amount_block.text)
        if amount is None:
            continue

        item = LineItem(amount=amount)
        for name in ("quantity", "unit_price"):
            if name not in cols:
                continue
            cand = min(
                (b for b in row if b is not amount_block),
                key=lambda b: abs(b.cx - cols[name]),
                default=None,
            )
            if cand is None:
                continue
            if abs(cand.cx - cols[name]) > max_snap:
                continue
            if abs(cand.cx - cols[name]) > abs(cand.cx - amount_x):
                continue
            value = parse_money(cand.text)
            if value is not None:
                setattr(item, name, value)

        desc_parts = [
            b.text for b in row
            if b is not amount_block
            and abs(b.cx - desc_x) < abs(b.cx - amount_x)
            and any(ch.isalpha() for ch in b.text)
        ]
        if desc_parts:
            item.description = _norm(" ".join(desc_parts))
        if item.description or item.quantity is not None:
            items.append(item)
        if len(items) >= 25:
            break
    return items


def _coerce(field_name: str, raw: str):
    if field_name in ("subtotal", "tax", "total"):
        return parse_money(raw)
    if field_name.endswith("_date"):
        return parse_date(raw)
    if _is_labelish(raw):
        return None
    return raw


#: Fields printed as a single self-contained token rather than as a
#: label/value pair. "VAT-732719211" *is* the tax id; there is no separate
#: value sitting beside it, and looking for one bound tax_id to whatever
#: happened to be nearby - the invoice number, or the currency.
_SELF_VALUED = {"tax_id"}
#: Searched anywhere in the block, not anchored: the compact template prints
#: "Leeds - VAT-870854579" as one line and OCR returns it as one block. The
#: 6-digit floor keeps this from swallowing "INV-2024-8929", whose numeric run
#: is only four digits.
_SELF_VALUE_RE = re.compile(r"\b[A-Za-z]{2,4}[-\s]?\d{6,}\b")


def _bind(page: Page, field_name: str, patterns: tuple[str, ...]):
    """Walk label candidates and their candidate values until one typechecks."""
    for label in page.find_labels(patterns):
        text = _norm(label.text)
        if field_name in _SELF_VALUED:
            found = _SELF_VALUE_RE.search(text)
            if found:
                return found.group(0), label.confidence
        for raw in page.candidate_values(label):
            value = _coerce(field_name, raw)
            if value not in (None, ""):
                return value, label.confidence
    return None, 0.0


_QTY_X_PRICE = re.compile(
    rf"(\d[\d,]*(?:\.\d+)?)\s*[xX*×]\s*((?:{_CURRENCY})?\s*\d[\d,]*(?:\.\d+)?)"
)


def _extract_items_headerless(page: Page, inv: InvoiceFields) -> list[LineItem]:
    """Receipt-style layouts with no table header.

    The tell is a "3 x £12.50" run beside a right-aligned amount, with the
    description on the line above.
    """
    items: list[LineItem] = []
    totals = {v for v in (inv.subtotal, inv.tax, inv.total) if v is not None}
    for ri, row in enumerate(page.rows):
        joined = " ".join(b.text for b in row)
        m = _QTY_X_PRICE.search(joined)
        if not m:
            continue
        qty = parse_money(m.group(1))
        unit = parse_money(m.group(2))
        amounts = [
            parse_money(b.text) for b in row
            if b.box[0] > page.rows[ri][0].box[0] and parse_money(b.text) is not None
        ]
        amount = None
        for cand in amounts:
            if cand in (qty, unit) or cand in totals:
                continue
            amount = cand
        if amount is None and qty is not None and unit is not None:
            amount = round(qty * unit, 2)

        description = None
        if ri > 0:
            prev = " ".join(b.text for b in page.rows[ri - 1]
                            if any(ch.isalpha() for ch in b.text))
            if prev and not _is_labelish(prev):
                description = _norm(prev)
        items.append(LineItem(description=description, quantity=qty,
                              unit_price=unit, amount=amount))
        if len(items) >= 25:
            break
    return items


def parse_invoice(ocr: OCRResult, rtl: bool = False) -> tuple[InvoiceFields, dict[str, float]]:
    page = Page(ocr, rtl=rtl)
    inv = InvoiceFields()
    conf: dict[str, float] = {}

    # Bind the most specific fields first so the looser patterns cannot claim
    # their blocks - "due date" before "date", "total due" before "total".
    order = ("invoice_no", "due_date", "issue_date", "tax_id", "buyer_name",
             "subtotal", "tax", "total", "currency")
    for field_name in order:
        value, c = _bind(page, field_name, _INVOICE_LABELS[field_name])
        if value in (None, ""):
            continue
        setattr(inv, field_name, value)
        conf[field_name] = c

    # "Tax" and the tax-registration number share a prefix in both English and
    # Urdu; if they collided, drop the one that is obviously the wrong type.
    if inv.tax is not None and inv.tax_id and _key(str(inv.tax)) == _key(inv.tax_id):
        inv.tax = None
        conf.pop("tax", None)

    # Vendor: the largest-text block in the top fifth of the page that is not
    # the word "INVOICE". Works across all three templates.
    if page.blocks:
        top_cut = min(b.box[1] for b in page.blocks) + 0.22 * (
            max(b.box[3] for b in page.blocks) - min(b.box[1] for b in page.blocks)
        )
        header_blocks = [
            b for b in page.blocks
            if b.box[3] <= top_cut
            and _key(b.text) not in ("invoice", "receipt", "billto", "رسید")
            and not _is_labelish(b.text)          # "Invoice No:" is a label, not a vendor
            and sum(ch.isalpha() for ch in b.text) >= 4
        ]
        if header_blocks:
            vendor = max(header_blocks, key=lambda b: (b.box[3] - b.box[1]) * 1000 + len(b.text))
            inv.vendor_name = _norm(vendor.text)
            conf["vendor_name"] = vendor.confidence

    inv.line_items = _extract_line_items(page) or _extract_items_headerless(page, inv)

    if inv.currency is None:
        joined = ocr.text
        for code in ("GBP", "PKR", "USD", "EUR"):
            if code in joined:
                inv.currency = code
                break
        else:
            if "£" in joined:
                inv.currency = "GBP"
            elif "Rs" in joined:
                inv.currency = "PKR"

    # A total sitting alone at the bottom right is common enough to be worth a
    # dedicated fallback when the label lookup missed.
    if inv.total is None and page.rows:
        for row in reversed(page.rows[-6:]):
            money = [parse_money(b.text) for b in row]
            money = [m for m in money if m is not None]
            if money:
                inv.total = max(money)
                conf["total"] = 0.4
                break
    return inv, conf


# ------------------------------------------------------------------- ID cards

_ID_LABELS: dict[str, tuple[str, ...]] = {
    "full_name": ("name", "holder name", "نام"),
    "father_name": ("father name", "fathers name", "father", "ولدیت"),
    "id_number": ("identity number", "id number", "cnic", "identity no", "شناختی نمبر"),
    "date_of_birth": ("date of birth", "dob", "birth", "تاریخ پیدائش"),
    "issue_date": ("date of issue", "issue date", "issued", "تاریخ اجرا"),
    "expiry_date": ("date of expiry", "expiry date", "expires", "تاریخ اختتام"),
    "gender": ("gender", "sex", "جنس"),
}


def parse_id_card(ocr: OCRResult, rtl: bool = False) -> tuple[IDCardFields, dict[str, float]]:
    page = Page(ocr, rtl=rtl)
    idc = IDCardFields()
    conf: dict[str, float] = {}

    # "Name" is a prefix of "Father Name", so bind the more specific one first.
    claimed: list[TextBlock] = []
    # "Name" is a prefix of "Father Name", so bind the more specific one first.
    for field_name in ("father_name", "id_number", "date_of_birth", "issue_date",
                       "expiry_date", "gender", "full_name"):
        for label in page.find_labels(_ID_LABELS[field_name]):
            if any(label is c for c in claimed):
                continue
            raw = next((v for v in page.candidate_values(label) if not _is_labelish(v)), None)
            if not raw:
                continue
            if field_name.endswith("_date") or field_name == "date_of_birth":
                # Keep the raw string when it is not a date - a name sitting in
                # a date field is exactly the anomaly the rules need to see.
                setattr(idc, field_name, parse_date(raw) or _norm(raw))
            elif field_name == "gender":
                g = _norm(raw).upper()[:1]
                setattr(idc, field_name, g if g in ("M", "F", "X") else _norm(raw))
            else:
                setattr(idc, field_name, _norm(raw))
            conf[field_name] = label.confidence
            claimed.append(label)
            break

    if not idc.id_number:
        m = _CNIC.search(ocr.text)
        if m:
            idc.id_number = re.sub(r"\s+", "", m.group(0))
            conf["id_number"] = 0.5
    return idc, conf


# ---------------------------------------------------------------------- forms

def parse_form(ocr: OCRResult, rtl: bool = False) -> tuple[FormFields, dict[str, float]]:
    page = Page(ocr, rtl=rtl)
    pairs: dict[str, str] = {}
    conf: dict[str, float] = {}
    for row in page.rows:
        if len(row) < 2:
            continue
        label, *rest = row
        key = _norm(re.sub(r"[:：]\s*$", "", label.text))
        if not key or len(key) > 48 or not any(ch.isalpha() for ch in key):
            continue
        value = _norm(" ".join(b.text for b in rest))
        if value:
            pairs[key] = value
            conf[key] = min(b.confidence for b in row)
    return FormFields(pairs=pairs), conf


# --------------------------------------------------------------- entry point

#: Cues, most specific first. Order is the whole design here: an application
#: form carries a national ID number, and an invoice may quote a customer's,
#: so a bare CNIC pattern must never be what decides the type. Testing the
#: title cues before the content cues sent all 24 forms to `id_card`.
_TITLE_CUES: tuple[tuple[DocType, tuple[str, ...]], ...] = (
    (DocType.FORM, ("applicationfor", "applicantname", "registrationform",
                    "applicationform")),
    (DocType.ID_CARD, ("nationalidentitycard", "identitycard", "identitynumber",
                       "شناختیکارڈ")),
    (DocType.INVOICE, ("invoice", "amountdue", "totaldue", "billto", "billedto",
                       "taxinvoice", "رسید", "کلرقم")),
)

#: Weaker structural cues, used only when no title matched.
_STRUCTURE_CUES: tuple[tuple[DocType, tuple[str, ...]], ...] = (
    (DocType.INVOICE, ("subtotal", "unitprice", "duedate", "issuedate",
                       "qty", "میزان", "فییونٹ")),
    (DocType.ID_CARD, ("dateofbirth", "fathername", "dateofexpiry")),
)


def classify(ocr: OCRResult) -> DocType:
    keys = {_key(b.text) for b in ocr.blocks}
    joined = _key(ocr.text)

    for doc_type, cues in _TITLE_CUES:
        if any(cue in joined or cue in keys for cue in cues):
            return doc_type

    # No title survived recognition. Fall back to counting structural cues and
    # take the strongest, which recovers invoices whose heading was garbled.
    scores = {
        doc_type: sum(1 for cue in cues if cue in joined)
        for doc_type, cues in _STRUCTURE_CUES
    }
    best = max(scores, key=lambda k: scores[k])
    if scores[best] >= 2:
        return best

    # A CNIC on its own is the weakest evidence there is, so it only decides
    # when nothing else did.
    if _CNIC.search(ocr.text) is not None:
        return DocType.ID_CARD
    return DocType.UNKNOWN


def extract(ocr: OCRResult, doc_type: DocType, script: Script) -> Extraction:
    rtl = script is Script.ARABIC
    ex = Extraction(doc_type=doc_type, method="layout-parser")
    if doc_type is DocType.INVOICE:
        ex.invoice, ex.field_confidence = parse_invoice(ocr, rtl)
    elif doc_type is DocType.ID_CARD:
        ex.id_card, ex.field_confidence = parse_id_card(ocr, rtl)
    elif doc_type is DocType.FORM:
        ex.form, ex.field_confidence = parse_form(ocr, rtl)
    return ex
