"""A tiny recording canvas.

Every string drawn is also recorded with its pixel box, which gives us three
things for free: exact ground-truth text in the same reading order the OCR
result uses, per-field boxes for targeted tampering, and a layout ground truth
for the extraction eval.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from docai.data.render import paper, shape_rtl
from docai.schemas import OCRResult, TextBlock


@dataclass
class Placement:
    text: str                      # logical text (ground truth)
    box: tuple[int, int, int, int]
    field: str | None = None


@dataclass
class Canvas:
    width: int
    height: int
    rng: random.Random
    img: Image.Image = field(init=False)
    draw: ImageDraw.ImageDraw = field(init=False)
    placements: list[Placement] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.img = paper(self.width, self.height, self.rng)
        self.draw = ImageDraw.Draw(self.img)

    # ------------------------------------------------------------------ text
    def text(
        self,
        xy: tuple[int, int],
        s: str,
        font: ImageFont.FreeTypeFont,
        fill: tuple[int, int, int] = (26, 26, 30),
        anchor: str = "la",
        field_name: str | None = None,
        rtl: bool = False,
        record: bool = True,
    ) -> tuple[int, int, int, int]:
        drawn = shape_rtl(s) if rtl else s
        box = self.draw.textbbox(xy, drawn, font=font, anchor=anchor)
        self.draw.text(xy, drawn, font=font, fill=fill, anchor=anchor)
        box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        if record and s.strip():
            self.placements.append(Placement(text=s, box=box, field=field_name))
        return box

    # ----------------------------------------------------------------- shapes
    def line(self, xy0, xy1, fill=(150, 150, 158), width: int = 1) -> None:
        self.draw.line([xy0, xy1], fill=fill, width=width)

    def rect(self, box, fill=None, outline=None, width: int = 1) -> None:
        self.draw.rectangle(box, fill=fill, outline=outline, width=width)

    # ------------------------------------------------------------------ truth
    def ground_truth_text(self, rtl: bool | None = None) -> str:
        """Reading-order text, using the exact grouping the OCR result uses.

        `rtl` is passed explicitly by the generator, which knows which script
        it just rendered - more reliable than re-detecting it from a page
        that mixes Urdu labels with Latin invoice numbers and digits.
        """
        blocks = [TextBlock(text=p.text, confidence=1.0, box=p.box) for p in self.placements]
        return OCRResult(engine="ground-truth", blocks=blocks).reading_order(rtl)

    def field_boxes(self) -> dict[str, tuple[int, int, int, int]]:
        out: dict[str, tuple[int, int, int, int]] = {}
        for p in self.placements:
            if p.field:
                out[p.field] = p.box
        return out

    def save(self, path: Path, quality: int = 92) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in (".jpg", ".jpeg"):
            self.img.save(path, quality=quality, subsampling=1)
        else:
            self.img.save(path)
