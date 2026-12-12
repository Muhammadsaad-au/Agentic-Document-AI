"""Check-digit algorithms, against published vectors where they exist."""
from __future__ import annotations

import pytest

from docai.rules.checksums import (
    format_cnic,
    iban_is_valid,
    iban_with_valid_checksum,
    luhn_check_digit,
    luhn_is_valid,
    synthetic_cnic_is_valid,
)


@pytest.mark.parametrize("number", [
    "4539578763621486",      # valid test PAN
    "4111111111111111",      # Visa test number
    "5500005555555559",      # Mastercard test number
])
def test_luhn_accepts_known_valid(number):
    assert luhn_is_valid(number)


@pytest.mark.parametrize("number", [
    "4539578763621487",
    "4111111111111112",
    "1234567812345678",
])
def test_luhn_rejects_corrupted(number):
    assert not luhn_is_valid(number)


def test_luhn_check_digit_round_trip():
    payload = "453957876362148"
    assert luhn_is_valid(payload + luhn_check_digit(payload))


@pytest.mark.parametrize("iban", [
    "GB29NWBK60161331926819",       # canonical example from ISO 13616
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
])
def test_iban_accepts_published_examples(iban):
    assert iban_is_valid(iban)


def test_iban_rejects_single_digit_change():
    good = "GB29NWBK60161331926819"
    bad = good[:5] + "9" + good[6:]
    assert iban_is_valid(good) and not iban_is_valid(bad)


def test_iban_generation_is_self_consistent():
    generated = iban_with_valid_checksum("PK", "NWBK1234567890123")
    assert iban_is_valid(generated)


def test_synthetic_cnic_round_trip_and_sensitivity():
    cnic = format_cnic("351012345678")
    assert synthetic_cnic_is_valid(cnic)

    # Changing any body digit must break the check digit; that is the whole
    # point of the detector this scheme exercises.
    digits = cnic.replace("-", "")
    for i in range(12):
        mutated = list(digits)
        mutated[i] = str((int(mutated[i]) + 1) % 10)
        joined = "".join(mutated)
        candidate = f"{joined[:5]}-{joined[5:12]}-{joined[12]}"
        assert not synthetic_cnic_is_valid(candidate), f"digit {i} change went undetected"


def test_synthetic_cnic_rejects_wrong_shape():
    assert not synthetic_cnic_is_valid("123-456-7")
    assert not synthetic_cnic_is_valid("not a cnic")
