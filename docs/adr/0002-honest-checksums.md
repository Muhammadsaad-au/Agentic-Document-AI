# ADR-0002: Do not claim CNIC checksum validation

**Status:** accepted
**Date:** 2026-08-23

## Context

The validation agent checks identity numbers on ID cards and forms. A natural
feature to advertise is "CNIC checksum validation".

NADRA does not publish a check-digit algorithm for the Pakistani CNIC. There is
no specification to implement and nothing to verify a real CNIC against. Any
"CNIC checksum" in a portfolio project is therefore either invented or copied
from someone else's invention.

## Decision

Implement three algorithms and label each one accurately.

| Algorithm | Standard | Applied to | Real standard? |
|---|---|---|---|
| Luhn | ISO/IEC 7812-1 | payment card numbers | yes |
| MOD 97-10 | ISO 7064 | IBANs | yes |
| Weighted mod-11 | none — ours | synthetic CNICs | **no** |

The third is named `synthetic_cnic_check_digit`, is documented as a stand-in in
its module docstring, and every flag it raises says so in the user-facing
message.

## Consequences

The corpus generator produces CNICs carrying this synthetic check digit, and the
`break_id_checksum` attack alters a body digit while leaving the printed check
digit intact. That is a genuine end-to-end exercise of the checksum code path,
and the precision and recall it produces are real measurements *of the
detector*.

They say nothing about real CNICs, and the report does not imply otherwise.

The IBAN and Luhn checks carry no such caveat: they are real standards applied
to real formats, and `tests/test_checksums.py` verifies them against published
vectors (`GB29NWBK60161331926819`, `4539578763621486`).

## Why bother

An invented checksum quietly presented as a real one is the kind of claim that
survives a demo and fails a technical interview. Naming it costs one sentence
and makes every other number in the report more believable.
