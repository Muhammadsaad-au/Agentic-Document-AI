"""Ground-truth record generation (data only, no pixels)."""
from __future__ import annotations

import datetime as dt
import random

from docai.data import vocab
from docai.rules.checksums import format_cnic, iban_with_valid_checksum, luhn_check_digit

CURRENCIES = {"latin": ("GBP", "£"), "arabic": ("PKR", "Rs")}


def _money(x: float) -> float:
    return round(x + 1e-9, 2)


def invoice_record(rng: random.Random, script: str = "latin") -> dict:
    is_ur = script == "arabic"
    code, symbol = CURRENCIES["arabic" if is_ur else "latin"]

    issue = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randint(0, 640))
    terms = rng.choice([7, 14, 30, 30, 45, 60])
    due = issue + dt.timedelta(days=terms)

    n_items = rng.randint(2, 5)
    pool = vocab.UR_ITEMS if is_ur else [d for d, _ in vocab.EN_ITEMS]
    picks = rng.sample(pool, min(n_items, len(pool)))

    items = []
    for desc in picks:
        qty = rng.choice([1, 1, 2, 3, 4, 5, 6, 10, 12, 20, 25])
        scale = rng.choice([1, 1, 10]) if is_ur else 1
        unit = _money(rng.uniform(4, 480) * scale)
        items.append(
            {"description": desc, "quantity": float(qty),
             "unit_price": unit, "amount": _money(qty * unit)}
        )

    subtotal = _money(sum(i["amount"] for i in items))
    tax_rate = 0.17 if is_ur else rng.choice([0.20, 0.20, 0.05])
    tax = _money(subtotal * tax_rate)
    total = _money(subtotal + tax)

    vendor = rng.choice(vocab.UR_VENDORS if is_ur else vocab.EN_VENDORS)
    buyer = rng.choice(vocab.UR_BUYERS if is_ur else vocab.EN_BUYERS)
    city = rng.choice(vocab.UR_CITIES if is_ur else vocab.EN_CITIES)

    prefix = rng.choice(["INV", "INV", "BILL", "SI"])
    invoice_no = f"{prefix}-{issue.year}-{rng.randint(1, 9999):04d}"

    bban = f"{rng.randint(10**5, 10**6 - 1)}{rng.randint(10**11, 10**12 - 1)}"
    iban = iban_with_valid_checksum("PK" if is_ur else "GB", f"NWBK{bban}"[:18])

    return {
        "invoice_no": invoice_no,
        "issue_date": issue.isoformat(),
        "due_date": due.isoformat(),
        "vendor_name": vendor,
        "buyer_name": buyer,
        "currency": code,
        "line_items": items,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "tax_id": f"{'NTN' if is_ur else 'VAT'}-{rng.randint(10**8, 10**9 - 1)}",
        # extras used for rendering / forensic rules, not part of the extraction schema
        "_symbol": symbol,
        "_tax_rate": tax_rate,
        "_city": city,
        "_iban": iban,
        "_terms_days": terms,
    }


def id_card_record(rng: random.Random, script: str = "latin") -> dict:
    is_ur = script == "arabic"
    names = vocab.UR_NAMES if is_ur else vocab.EN_NAMES
    name = rng.choice(names)
    father = rng.choice([n for n in names if n != name])

    dob = dt.date(1960, 1, 1) + dt.timedelta(days=rng.randint(0, 16000))
    issue = dt.date(2015, 1, 1) + dt.timedelta(days=rng.randint(0, 3300))
    expiry = issue + dt.timedelta(days=365 * 10)

    first12 = f"{rng.choice([35, 42, 61, 17, 33])}{rng.randint(10**9, 10**10 - 1)}"[:12]
    return {
        "full_name": name,
        "father_name": father,
        "id_number": format_cnic(first12),
        "date_of_birth": dob.isoformat(),
        "issue_date": issue.isoformat(),
        "expiry_date": expiry.isoformat(),
        "gender": rng.choice(["M", "F"]),
        "_country": "Pakistan",
    }


def form_record(rng: random.Random) -> dict:
    name = rng.choice(vocab.EN_NAMES)
    dob = dt.date(1970, 1, 1) + dt.timedelta(days=rng.randint(0, 14000))
    signed = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randint(0, 600))
    slug = name.lower().replace(" ", ".")
    first12 = f"{rng.choice([35, 42, 61])}{rng.randint(10**9, 10**10 - 1)}"[:12]
    card = f"4{rng.randint(10**14, 10**15 - 1)}"
    pairs = {
        "Applicant Name": name,
        "Date of Birth": dob.strftime("%d/%m/%Y"),
        "National ID": format_cnic(first12),
        "Email Address": f"{slug}@example.org",
        "Telephone": f"+44 7{rng.randint(10**8, 10**9 - 1)}",
        "Street Address": f"{rng.randint(1, 240)} {rng.choice(['Oak','Mill','Church','Station','Grove'])} Road",
        "City": rng.choice(vocab.EN_CITIES),
        "Postal Code": f"{rng.choice(['M','BS','LS','S','CF','G'])}{rng.randint(1,40)} {rng.randint(1,9)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}",
        "Employer": rng.choice(vocab.EN_BUYERS),
        "Position Held": rng.choice(vocab.JOBS),
        "Annual Income": f"£{rng.randint(18, 95) * 1000:,}",
        "Date Signed": signed.strftime("%d/%m/%Y"),
    }
    return {"pairs": pairs, "_card": card + luhn_check_digit(card)}
