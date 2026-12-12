"""Check-digit algorithms used by the validation agent.

Two of these are real, published standards and are used here exactly as
specified:

* **Luhn (ISO/IEC 7812-1)** — payment card numbers.
* **ISO 7064 MOD 97-10** — IBAN validation.

The third is *not* a real standard and is labelled as such everywhere it is
used. NADRA does not publish a check-digit algorithm for Pakistani CNICs, so
there is nothing to verify against. Inventing one and quietly calling it "CNIC
validation" would be dishonest, so this module exposes it as
`synthetic_cnic_check_digit` and the synthetic ID corpus is generated with it.
It exercises the checksum code path end to end and produces genuine
precision/recall for the *detector*; it says nothing about real CNICs.
See docs/adr/0002-honest-checksums.md.
"""
from __future__ import annotations

import re

_NON_DIGIT = re.compile(r"\D")


def luhn_is_valid(number: str) -> bool:
    digits = _NON_DIGIT.sub("", number)
    if len(digits) < 12:
        return False
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(payload: str) -> str:
    digits = _NON_DIGIT.sub("", payload)
    total, parity = 0, (len(digits) + 1) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def iban_is_valid(iban: str) -> bool:
    s = re.sub(r"\s+", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def iban_with_valid_checksum(country: str, bban: str) -> str:
    body = bban + country + "00"
    numeric = "".join(str(int(c, 36)) for c in body)
    check = 98 - (int(numeric) % 97)
    return f"{country}{check:02d}{bban}"


# ------------------------------------------------- synthetic (NOT a standard)

CNIC_RE = re.compile(r"^(\d{5})-?(\d{7})-?(\d)$")


def synthetic_cnic_check_digit(first12: str) -> str:
    """Weighted mod-11 digit over the first 12 CNIC digits.

    A *stand-in*, not a NADRA algorithm. See module docstring.
    """
    digits = _NON_DIGIT.sub("", first12)[:12]
    if len(digits) != 12:
        raise ValueError("expected 12 digits")
    weights = [2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7]
    total = sum(int(d) * w for d, w in zip(digits, weights, strict=True))
    return str((11 - total % 11) % 11 % 10)


def synthetic_cnic_is_valid(cnic: str) -> bool:
    m = CNIC_RE.match(cnic.strip())
    if not m:
        return False
    a, b, c = m.groups()
    return synthetic_cnic_check_digit(a + b) == c


def format_cnic(first12: str) -> str:
    d = _NON_DIGIT.sub("", first12)[:12]
    return f"{d[:5]}-{d[5:12]}-{synthetic_cnic_check_digit(d)}"
