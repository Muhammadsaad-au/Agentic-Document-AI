# ADR-0005: The layout parser is a first-class extractor, not a stub

**Status:** accepted
**Date:** 2026-08-23

## Context

The extraction agent turns OCR output into typed fields. The intended primary
implementation is an LLM structured-output call. That requires an API key, a
network round trip, and a per-document cost.

A project whose headline numbers cannot be reproduced without someone's API key
is a project whose numbers cannot be checked.

## Decision

Implement a deterministic, layout-aware parser good enough to carry the pipeline
on its own, and treat the LLM as an alternative back end behind the same
interface rather than as the only path.

The parser works on OCR **geometry**, not concatenated text. It groups blocks
into visual rows by vertical overlap, finds label blocks by
most-specific-pattern-first matching, and looks for each value where a human
would look: in the same block after a colon, then along the row, then directly
beneath. Table rows are recovered by locating a header, taking its column x
positions as anchors, and snapping cells to the nearest column within a distance
ceiling — beyond that ceiling it abstains rather than guessing, so a row where
OCR dropped the quantity reports `None` instead of silently promoting the unit
price.

## Consequences

`results/RESULTS.md` is reproducible on a clean checkout with no keys, no
network and no system binaries. When a key *is* configured, both extractors run
against identical inputs and the report compares them directly — the parser
becomes the control rather than a fallback nobody measures.

It also failed usefully. Building it surfaced defects an LLM extractor would
have papered over:

- the key-normalisation function stripped Urdu labels to the empty string, and
  `"anything".startswith("")` is True, so a single Urdu variant in a pattern
  list matched every block on the page;
- the skew estimator silently returned 0.00 on narrow pages because its
  dilation kernel was sized from page width, which was splitting single table
  rows in two and scrambling every column-based extraction downstream.

Both were pipeline defects, not parser defects, and both would have been
invisible behind a model that reads text in whatever order it likes.

## Cost

It is more code than a prompt, and it is genuinely specific to the document
families it handles. A new layout family means new label patterns and possibly a
new table strategy. That is the honest trade for reproducibility, and the LLM
path exists precisely for documents whose layouts were never anticipated.
