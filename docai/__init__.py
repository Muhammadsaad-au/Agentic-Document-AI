"""Agentic Document AI Pipeline."""
from __future__ import annotations

import sys

__version__ = "0.1.0"


def _force_utf8_console() -> None:
    """Windows consoles default to cp1252 and blow up on Urdu output.

    Every CLI in this project prints document text, so reconfigure the streams
    once at import time rather than sprinkling `errors='replace'` everywhere.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and getattr(stream, "encoding", "").lower() not in ("utf-8", "utf8"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_force_utf8_console()
