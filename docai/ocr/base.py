"""OCR provider contract.

Every engine - classic, ONNX, cloud VLM - returns the same `OCRResult`, so the
router, the eval harness and the extraction agent never learn which engine ran.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from docai.schemas import OCRResult, Script


class OCRProvider(ABC):
    name: str = "abstract"
    #: Scripts this engine is expected to handle competently.
    supports: tuple[Script, ...] = (Script.LATIN,)
    #: True when the engine costs money or needs the network.
    metered: bool = False

    @classmethod
    @abstractmethod
    def available(cls) -> bool:
        """Can this engine actually run right now, on this machine?"""

    @abstractmethod
    def _run(self, image: np.ndarray) -> OCRResult:
        ...

    def read(self, image: np.ndarray) -> OCRResult:
        start = time.perf_counter()
        try:
            result = self._run(image)
        except Exception as exc:  # engines fail in creative ways; never take the graph down
            result = OCRResult(engine=self.name, error=f"{type(exc).__name__}: {exc}")
        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def __repr__(self) -> str:  # pragma: no cover - debugging affordance
        return f"<{type(self).__name__} name={self.name!r} available={self.available()}>"
