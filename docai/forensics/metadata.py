"""File-level provenance signals.

Cheap to compute, occasionally decisive, and never sufficient on its own:
absent EXIF means "saved by something that strips EXIF", which is most image
editors *and* most scanners. Weighted accordingly in the rule engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import ExifTags, Image

_EDITOR_HINTS = ("photoshop", "gimp", "paint.net", "affinity", "pixelmator",
                 "lightroom", "snapseed", "canva", "inkscape")


@dataclass
class MetadataResult:
    exif_present: bool = False
    software: str | None = None
    editor_signature: str | None = None
    quantization_tables: int = 0
    estimated_quality: int | None = None
    notes: list[str] = field(default_factory=list)


def _estimate_quality(img: Image.Image) -> int | None:
    """Rough JPEG quality from the luminance quantisation table."""
    tables = getattr(img, "quantization", None)
    if not tables:
        return None
    table = tables.get(0)
    if table is None:
        return None
    mean = sum(table) / len(table)
    # Monotone approximation of the libjpeg scaling curve; good to a few points.
    if mean <= 1:
        return 100
    q = 100 - (mean * 100.0) / (2.0 * mean + 50.0)
    return max(1, min(100, int(round(q * 1.35))))


def inspect(path: str | Path) -> MetadataResult:
    path = Path(path)
    res = MetadataResult()
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            res.exif_present = bool(exif)
            if exif:
                tag_by_id = {v: k for k, v in ExifTags.TAGS.items()}
                sw = exif.get(tag_by_id.get("Software", -1))
                if sw:
                    res.software = str(sw)
                    low = res.software.lower()
                    for hint in _EDITOR_HINTS:
                        if hint in low:
                            res.editor_signature = hint
                            break
            tables = getattr(img, "quantization", None) or {}
            res.quantization_tables = len(tables)
            res.estimated_quality = _estimate_quality(img)
    except Exception as exc:
        res.notes.append(f"metadata read failed: {type(exc).__name__}: {exc}")
    return res
