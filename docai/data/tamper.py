"""Forgery injection.

Each attack is chosen so that at least one *independent* detector can find it -
arithmetic, temporal logic, a check digit, or a pixel-level forensic. Nothing
in the saved image marks it as tampered; the label lives only in the manifest,
so the forgery precision/recall numbers are honest.

Attacks operate on the rendered Canvas (before capture degradation) and return
the mutated ground-truth record alongside a description of what was done.
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from docai.data.canvas import Canvas
from docai.data.render import font, latin_families
from docai.rules.checksums import CNIC_RE

INK = (26, 26, 30)


@dataclass
class TamperReport:
    kind: str
    description: str
    regions: list[tuple[int, int, int, int]]
    detectable_by: list[str]


def _page_bg(c: Canvas, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Sample the paper colour just outside a box so the patch blends in."""
    x0, y0, x1, y1 = box
    px = c.img.load()
    sx = min(c.img.width - 1, x1 + 6)
    sy = max(0, y0 - 6)
    return px[sx, sy]


def _repaint(
    c: Canvas,
    box: tuple[int, int, int, int],
    new_text: str,
    rng: random.Random,
    anchor: str = "ra",
    recompress_q: int | None = 58,
) -> tuple[int, int, int, int]:
    """Erase a value and draw a replacement, the way a naive forger would.

    The replacement is drawn with a different font family and then locally
    re-encoded at a lower JPEG quality. That double-compression boundary is
    exactly what Error Level Analysis is looking for.
    """
    x0, y0, x1, y1 = box
    pad = 4
    region = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    bg = _page_bg(c, box)
    d = ImageDraw.Draw(c.img)
    d.rectangle(region, fill=bg)

    reg, bold = rng.choice(latin_families())
    size = max(12, int((y1 - y0) * 1.18))
    f = font(rng.choice([reg, bold]), size)
    anchor_xy = (x1, y0) if anchor == "ra" else (x0, y0)
    d.text(anchor_xy, new_text, font=f, fill=INK, anchor="ra" if anchor == "ra" else "la")

    if recompress_q is not None:
        patch = c.img.crop(region)
        buf = io.BytesIO()
        patch.save(buf, format="JPEG", quality=recompress_q, subsampling=2)
        buf.seek(0)
        c.img.paste(Image.open(buf).convert("RGB"), (region[0], region[1]))

    _retext(c, box, new_text)
    return region


def _retext(c: Canvas, box: tuple[int, int, int, int], new_text: str) -> None:
    """Keep the recorded ground truth in step with the pixels we just changed."""
    for p in c.placements:
        if p.box == box:
            p.text = new_text
            return


def _fmt_like(original: str, value: float) -> str:
    """Keep the currency symbol / grouping style of the string being replaced."""
    prefix = ""
    for ch in original:
        if ch.isdigit():
            break
        prefix += ch
    return f"{prefix}{value:,.2f}"


# --------------------------------------------------------------------- attacks

def inflate_total(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    boxes = c.field_boxes()
    if "total" not in boxes:
        return None
    old = rec["total"]
    factor = rng.choice([1.4, 1.8, 2.2, 3.0])
    new = round(old * factor, 2)
    shown = _fmt_like(f"{rec['_symbol']}0", new) if "_symbol" in rec else f"{new:,.2f}"
    region = _repaint(c, boxes["total"], shown, rng)
    rec["total"] = new
    return TamperReport(
        kind="inflate_total",
        description=f"Invoice total repainted from {old:,.2f} to {new:,.2f}",
        regions=[region],
        detectable_by=["arithmetic:subtotal_plus_tax", "forensic:ela"],
    )


def edit_line_amount(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    boxes = c.field_boxes()
    idxs = [i for i in range(len(rec["line_items"])) if f"item{i}_amount" in boxes]
    if not idxs:
        return None
    i = rng.choice(idxs)
    item = rec["line_items"][i]
    old = item["amount"]
    new = round(old * rng.uniform(1.5, 3.5), 2)
    shown = _fmt_like(f"{rec['_symbol']}0", new) if "_symbol" in rec else f"{new:,.2f}"
    region = _repaint(c, boxes[f"item{i}_amount"], shown, rng)
    item["amount"] = new
    return TamperReport(
        kind="edit_line_amount",
        description=f"Line {i + 1} amount repainted from {old:,.2f} to {new:,.2f}",
        regions=[region],
        detectable_by=["arithmetic:line_item_math", "arithmetic:subtotal_sum", "forensic:ela"],
    )


def rollback_date(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    """Push the due date before the issue date - a backdating tell."""
    import datetime as dt

    boxes = c.field_boxes()
    if "due_date" not in boxes:
        return None
    issue = dt.date.fromisoformat(rec["issue_date"])
    new = issue - dt.timedelta(days=rng.randint(5, 120))
    region = _repaint(c, boxes["due_date"], new.isoformat(), rng, recompress_q=None)
    old = rec["due_date"]
    rec["due_date"] = new.isoformat()
    return TamperReport(
        kind="rollback_date",
        description=f"Due date changed from {old} to {new.isoformat()} (now precedes issue date)",
        regions=[region],
        detectable_by=["temporal:due_after_issue"],
    )


def break_id_checksum(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    boxes = c.field_boxes()
    if "id_number" not in boxes:
        return None
    old = rec["id_number"]
    m = CNIC_RE.match(old)
    if not m:
        return None
    a, b, _check = m.groups()
    # Alter a body digit and keep the printed check digit - the classic tell.
    body = list(a + b)
    pos = rng.randrange(len(body))
    body[pos] = str((int(body[pos]) + rng.randint(1, 8)) % 10)
    joined = "".join(body)
    new = f"{joined[:5]}-{joined[5:12]}-{_check}"
    region = _repaint(c, boxes["id_number"], new, rng, anchor="la")
    rec["id_number"] = new
    return TamperReport(
        kind="break_id_checksum",
        description=f"Identity number altered from {old} to {new}; check digit no longer agrees",
        regions=[region],
        detectable_by=["checksum:cnic_synthetic", "forensic:ela"],
    )


def copy_move(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    """Clone a text patch over another area - covers up or duplicates content."""
    placements = [p for p in c.placements if (p.box[2] - p.box[0]) > 90 and (p.box[3] - p.box[1]) > 12]
    if len(placements) < 2:
        return None
    src, dst = rng.sample(placements, 2)
    sx0, sy0, sx1, sy1 = src.box
    w, h = sx1 - sx0, sy1 - sy0
    patch = c.img.crop((sx0, sy0, sx0 + w, sy0 + h))
    dx0, dy0 = dst.box[0], dst.box[1]
    if dx0 + w > c.img.width or dy0 + h > c.img.height:
        return None
    bg = _page_bg(c, dst.box)
    ImageDraw.Draw(c.img).rectangle((dx0 - 3, dy0 - 3, dst.box[2] + 3, dst.box[3] + 3), fill=bg)
    c.img.paste(patch, (dx0, dy0))

    # The clone physically replaces whatever was printed there, so the ground
    # truth has to follow the pixels - otherwise the extraction eval would
    # penalise a correct read.
    if dst.field:
        if dst.field in rec:
            rec[dst.field] = src.text
        elif isinstance(rec.get("pairs"), dict) and dst.field in rec["pairs"]:
            rec["pairs"][dst.field] = src.text
    dst.text = src.text

    return TamperReport(
        kind="copy_move",
        description=f"Region containing {src.text[:40]!r} cloned over {dst.text[:40]!r}",
        regions=[(sx0, sy0, sx1, sy1), (dx0, dy0, dx0 + w, dy0 + h)],
        detectable_by=["forensic:copy_move"],
    )


def splice_recompress(c: Canvas, rec: dict, rng: random.Random) -> TamperReport | None:
    """Paste back a heavily re-encoded block - pure ELA bait, no semantic change."""
    placements = [p for p in c.placements if (p.box[2] - p.box[0]) > 120]
    if not placements:
        return None
    target = rng.choice(placements)
    x0, y0, x1, y1 = target.box
    region = (max(0, x0 - 10), max(0, y0 - 10),
              min(c.img.width, x1 + 10), min(c.img.height, y1 + 10))
    patch = c.img.crop(region)
    buf = io.BytesIO()
    patch.save(buf, format="JPEG", quality=rng.randint(30, 45), subsampling=2)
    buf.seek(0)
    spliced = Image.open(buf).convert("RGB")
    arr = np.asarray(spliced).astype(np.float32) * rng.uniform(0.985, 1.015)
    c.img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (region[0], region[1]))
    return TamperReport(
        kind="splice_recompress",
        description=f"Block around {target.text[:40]!r} re-encoded at low quality and spliced back",
        regions=[region],
        detectable_by=["forensic:ela"],
    )


INVOICE_ATTACKS = (inflate_total, edit_line_amount, rollback_date, copy_move, splice_recompress)
ID_ATTACKS = (break_id_checksum, copy_move, splice_recompress)
FORM_ATTACKS = (copy_move, splice_recompress)


def apply_random(c: Canvas, rec: dict, rng: random.Random, attacks) -> TamperReport | None:
    order = list(attacks)
    rng.shuffle(order)
    for fn in order:
        report = fn(c, rec, rng)
        if report is not None:
            return report
    return None
