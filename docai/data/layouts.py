"""Page layouts for the synthetic corpus.

Three distinct invoice templates plus ID-card and form layouts, so neither the
OCR engine nor the layout parser can succeed by memorising one design.
"""
from __future__ import annotations

import random

from docai.data import vocab
from docai.data.canvas import Canvas
from docai.data.render import arabic_families, font, latin_families

INK = (26, 26, 30)
MUTED = (95, 98, 108)
RULE = (168, 170, 180)

STREETS = ["Mill", "Kiln", "Quarry", "Foundry", "Wharf", "Chapel"]


def _fmt(sym: str, v: float) -> str:
    return f"{sym}{v:,.2f}"


# --------------------------------------------------------------- EN invoices

def invoice_classic(rec: dict, rng: random.Random) -> Canvas:
    reg, bold = rng.choice(latin_families())
    c = Canvas(1240, 1754, rng)
    f_title = font(bold, 46)
    f_h = font(bold, 21)
    f_b = font(reg, 19)
    f_s = font(reg, 16)
    sym = rec["_symbol"]

    c.text((90, 92), rec["vendor_name"], f_h, INK, field_name="vendor_name")
    c.text((90, 122), f"{rng.randint(1, 200)} {rng.choice(STREETS)} Street", f_s, MUTED)
    c.text((90, 146), f"{rec['_city']}, United Kingdom", f_s, MUTED)
    c.text((90, 170), rec["tax_id"], f_s, MUTED, field_name="tax_id")

    c.text((1150, 92), "INVOICE", f_title, INK, anchor="ra")

    y = 168
    for label, value, fld in (
        ("Invoice No", rec["invoice_no"], "invoice_no"),
        ("Issue Date", rec["issue_date"], "issue_date"),
        ("Due Date", rec["due_date"], "due_date"),
    ):
        c.text((980, y), f"{label}:", f_s, MUTED, anchor="ra")
        c.text((1150, y), value, f_b, INK, anchor="ra", field_name=fld)
        y += 30

    c.line((90, 300), (1150, 300), RULE)
    c.text((90, 322), "BILL TO", f_s, MUTED)
    c.text((90, 350), rec["buyer_name"], f_h, INK, field_name="buyer_name")

    ty = 440
    for x, label, anc in ((90, "DESCRIPTION", "la"), (760, "QTY", "ra"),
                          (930, "UNIT PRICE", "ra"), (1150, "AMOUNT", "ra")):
        c.text((x, ty), label, f_s, MUTED, anchor=anc)
    c.line((90, ty + 26), (1150, ty + 26), RULE)

    y = ty + 46
    for i, it in enumerate(rec["line_items"]):
        c.text((90, y), it["description"], f_b, INK, field_name=f"item{i}_description")
        c.text((760, y), f"{it['quantity']:g}", f_b, INK, anchor="ra", field_name=f"item{i}_quantity")
        c.text((930, y), _fmt(sym, it["unit_price"]), f_b, INK, anchor="ra", field_name=f"item{i}_unit_price")
        c.text((1150, y), _fmt(sym, it["amount"]), f_b, INK, anchor="ra", field_name=f"item{i}_amount")
        y += 42

    c.line((700, y + 10), (1150, y + 10), RULE)
    y += 32
    for label, value, fld, f_use in (
        ("Subtotal", rec["subtotal"], "subtotal", f_b),
        (f"Tax ({rec['_tax_rate'] * 100:g}%)", rec["tax"], "tax", f_b),
        ("TOTAL DUE", rec["total"], "total", f_h),
    ):
        c.text((950, y), label, f_use, MUTED if fld != "total" else INK, anchor="ra")
        c.text((1150, y), _fmt(sym, value), f_use, INK, anchor="ra", field_name=fld)
        y += 38

    c.text((90, y + 60), f"Payment within {rec['_terms_days']} days to {rec['_iban']}", f_s, MUTED)
    c.text((90, y + 86), f"Currency: {rec['currency']}", f_s, MUTED, field_name="currency")
    return c


def invoice_banded(rec: dict, rng: random.Random) -> Canvas:
    reg, bold = rng.choice(latin_families())
    c = Canvas(1240, 1754, rng)
    f_title = font(bold, 40)
    f_h = font(bold, 20)
    f_b = font(reg, 19)
    f_s = font(reg, 16)
    sym = rec["_symbol"]
    band = rng.choice([(31, 58, 95), (22, 82, 74), (86, 34, 52), (52, 46, 92)])

    c.rect((0, 0, 1240, 190), fill=band)
    c.text((80, 58), "INVOICE", f_title, (255, 255, 255))
    c.text((80, 118), rec["vendor_name"], f_h, (226, 230, 240), field_name="vendor_name")
    c.text((1160, 62), rec["invoice_no"], f_h, (255, 255, 255), anchor="ra", field_name="invoice_no")
    c.text((1160, 96), rec["tax_id"], f_s, (208, 214, 228), anchor="ra", field_name="tax_id")
    c.text((1160, 126), f"Currency {rec['currency']}", f_s, (208, 214, 228), anchor="ra",
           field_name="currency")

    grid = (
        ("Issued", rec["issue_date"], "issue_date"),
        ("Due", rec["due_date"], "due_date"),
        ("Billed To", rec["buyer_name"], "buyer_name"),
        ("Location", rec["_city"], None),
    )
    for i, (label, value, fld) in enumerate(grid):
        x = 80 + (i % 2) * 560
        y = 250 + (i // 2) * 92
        c.text((x, y), label.upper(), f_s, MUTED)
        c.text((x, y + 26), str(value), f_b, INK, field_name=fld)

    ty = 470
    c.rect((80, ty, 1160, ty + 34), fill=(238, 240, 246))
    c.text((96, ty + 8), "Item", f_s, MUTED)
    c.text((790, ty + 8), "Qty", f_s, MUTED, anchor="ra")
    c.text((960, ty + 8), "Rate", f_s, MUTED, anchor="ra")
    c.text((1144, ty + 8), "Total", f_s, MUTED, anchor="ra")

    y = ty + 52
    for i, it in enumerate(rec["line_items"]):
        if i % 2 == 1:
            c.rect((80, y - 8, 1160, y + 32), fill=(247, 248, 251))
        c.text((96, y), it["description"], f_b, INK, field_name=f"item{i}_description")
        c.text((790, y), f"{it['quantity']:g}", f_b, INK, anchor="ra", field_name=f"item{i}_quantity")
        c.text((960, y), _fmt(sym, it["unit_price"]), f_b, INK, anchor="ra", field_name=f"item{i}_unit_price")
        c.text((1144, y), _fmt(sym, it["amount"]), f_b, INK, anchor="ra", field_name=f"item{i}_amount")
        y += 46

    y += 30
    for label, value, fld in (("Subtotal", rec["subtotal"], "subtotal"),
                              (f"Tax {rec['_tax_rate'] * 100:g}%", rec["tax"], "tax")):
        c.text((960, y), label, f_b, MUTED, anchor="ra")
        c.text((1144, y), _fmt(sym, value), f_b, INK, anchor="ra", field_name=fld)
        y += 36
    c.rect((760, y, 1160, y + 56), fill=band)
    c.text((790, y + 16), "AMOUNT DUE", f_h, (255, 255, 255))
    c.text((1144, y + 16), _fmt(sym, rec["total"]), f_h, (255, 255, 255), anchor="ra", field_name="total")
    c.text((80, y + 120), f"Remit to {rec['_iban']} within {rec['_terms_days']} days.", f_s, MUTED)
    return c


def invoice_compact(rec: dict, rng: random.Random) -> Canvas:
    """Narrow, dense receipt - the hard case for layout parsing."""
    reg, bold = rng.choice(latin_families())
    c = Canvas(760, 1300, rng)
    f_h = font(bold, 22)
    f_b = font(reg, 18)
    f_s = font(reg, 15)
    sym = rec["_symbol"]

    c.text((380, 60), rec["vendor_name"], f_h, INK, anchor="ma", field_name="vendor_name")
    c.text((380, 92), f"{rec['_city']} - {rec['tax_id']}", f_s, MUTED, anchor="ma", field_name="tax_id")
    c.line((60, 130), (700, 130), RULE)

    y = 150
    for label, value, fld in (("Invoice", rec["invoice_no"], "invoice_no"),
                              ("Date", rec["issue_date"], "issue_date"),
                              ("Due", rec["due_date"], "due_date"),
                              ("Customer", rec["buyer_name"], "buyer_name"),
                              ("Currency", rec["currency"], "currency")):
        c.text((60, y), label, f_s, MUTED)
        c.text((700, y), str(value), f_b, INK, anchor="ra", field_name=fld)
        y += 32

    c.line((60, y + 8), (700, y + 8), RULE)
    y += 28
    for i, it in enumerate(rec["line_items"]):
        c.text((60, y), it["description"][:38], f_s, INK, field_name=f"item{i}_description")
        c.text((60, y + 24), f"{it['quantity']:g} x {_fmt(sym, it['unit_price'])}", f_s, MUTED,
               field_name=f"item{i}_unit_price")
        c.text((700, y + 24), _fmt(sym, it["amount"]), f_b, INK, anchor="ra", field_name=f"item{i}_amount")
        y += 62

    c.line((60, y), (700, y), RULE)
    y += 20
    for label, value, fld, fo in (("Subtotal", rec["subtotal"], "subtotal", f_b),
                                  (f"Tax {rec['_tax_rate'] * 100:g}%", rec["tax"], "tax", f_b),
                                  ("TOTAL", rec["total"], "total", f_h)):
        c.text((60, y), label, fo, MUTED if fld != "total" else INK)
        c.text((700, y), _fmt(sym, value), fo, INK, anchor="ra", field_name=fld)
        y += 36
    return c


EN_INVOICE_TEMPLATES = {
    "classic": invoice_classic,
    "banded": invoice_banded,
    "compact": invoice_compact,
}


# --------------------------------------------------------------- UR invoices

def invoice_urdu(rec: dict, rng: random.Random) -> Canvas:
    """Right-to-left mirror of the classic layout, rendered in Naskh."""
    fp = rng.choice(arabic_families())
    reg, _bold = rng.choice(latin_families())
    c = Canvas(1240, 1754, rng)
    f_title = font(fp, 54)
    f_h = font(fp, 30)
    f_b = font(fp, 26)
    f_s = font(fp, 22)
    f_num = font(reg, 20)
    lab = vocab.UR_LABELS

    c.text((1150, 92), rec["vendor_name"], f_h, INK, anchor="ra", rtl=True, field_name="vendor_name")
    c.text((1150, 138), rec["_city"], f_s, MUTED, anchor="ra", rtl=True)
    c.text((90, 92), lab["invoice"], f_title, INK, anchor="la", rtl=True)

    y = 180
    for label, value, fld in ((lab["invoice_no"], rec["invoice_no"], "invoice_no"),
                              (lab["date"], rec["issue_date"], "issue_date"),
                              (lab["due_date"], rec["due_date"], "due_date"),
                              (lab["tax_id"], rec["tax_id"], "tax_id")):
        c.text((1150, y), f"{label}:", f_s, MUTED, anchor="ra", rtl=True)
        c.text((830, y + 2), value, f_num, INK, anchor="ra", field_name=fld)
        y += 42

    c.line((90, y + 18), (1150, y + 18), RULE)
    y += 44
    c.text((1150, y), lab["buyer"] + ":", f_s, MUTED, anchor="ra", rtl=True)
    c.text((980, y), rec["buyer_name"], f_h, INK, anchor="ra", rtl=True, field_name="buyer_name")

    ty = y + 110
    c.text((1150, ty), lab["description"], f_s, MUTED, anchor="ra", rtl=True)
    c.text((640, ty), lab["qty"], f_s, MUTED, anchor="ra", rtl=True)
    c.text((450, ty), lab["unit_price"], f_s, MUTED, anchor="ra", rtl=True)
    c.text((200, ty), lab["amount"], f_s, MUTED, anchor="ra", rtl=True)
    c.line((90, ty + 40), (1150, ty + 40), RULE)

    yy = ty + 62
    for i, it in enumerate(rec["line_items"]):
        c.text((1150, yy), it["description"], f_b, INK, anchor="ra", rtl=True,
               field_name=f"item{i}_description")
        c.text((640, yy + 4), f"{it['quantity']:g}", f_num, INK, anchor="ra",
               field_name=f"item{i}_quantity")
        c.text((450, yy + 4), f"{it['unit_price']:,.2f}", f_num, INK, anchor="ra",
               field_name=f"item{i}_unit_price")
        c.text((200, yy + 4), f"{it['amount']:,.2f}", f_num, INK, anchor="ra",
               field_name=f"item{i}_amount")
        yy += 52

    c.line((90, yy + 10), (700, yy + 10), RULE)
    yy += 36
    for label, value, fld, fo in ((lab["subtotal"], rec["subtotal"], "subtotal", f_b),
                                  (lab["tax"], rec["tax"], "tax", f_b),
                                  (lab["total"], rec["total"], "total", f_h)):
        c.text((700, yy), f"{label}:", fo, MUTED, anchor="ra", rtl=True)
        c.text((300, yy + 4), f"{value:,.2f}", f_num, INK, anchor="ra", field_name=fld)
        yy += 46
    c.text((1150, yy + 40), lab["currency"], f_s, MUTED, anchor="ra", rtl=True, field_name="currency")
    return c


# ------------------------------------------------------------------ ID cards

def id_card(rec: dict, rng: random.Random, script: str = "latin") -> Canvas:
    reg, bold = rng.choice(latin_families())
    rtl = script == "arabic"
    fp = rng.choice(arabic_families()) if rtl else reg
    c = Canvas(1010, 640, rng)
    f_h = font(bold, 26)
    f_l = font(reg, 17)
    f_bold24 = font(bold, 24)
    f_rtl24 = font(fp, 26)

    tint = rng.choice([(226, 236, 246), (232, 240, 230), (244, 236, 226)])
    c.rect((0, 0, 1010, 110), fill=tint)
    c.rect((0, 0, 1009, 639), outline=(120, 124, 136), width=3)
    c.text((40, 36), "NATIONAL IDENTITY CARD", f_h, (32, 44, 66))
    c.text((970, 44), rec["_country"], f_l, (60, 70, 90), anchor="ra")

    # Portrait placeholder with real pixel noise, so ELA has texture to chew on
    px0, py0, px1, py1 = 40, 150, 280, 470
    c.rect((px0, py0, px1, py1), fill=(206, 208, 214), outline=(140, 144, 152))
    for _ in range(2400):
        x = rng.randint(px0 + 2, px1 - 2)
        y = rng.randint(py0 + 2, py1 - 2)
        g = rng.randint(110, 210)
        c.img.putpixel((x, y), (g, g, g))

    rows = (
        ("Name", rec["full_name"], "full_name"),
        ("Father Name", rec["father_name"], "father_name"),
        ("Identity Number", rec["id_number"], "id_number"),
        ("Date of Birth", rec["date_of_birth"], "date_of_birth"),
        ("Date of Issue", rec["issue_date"], "issue_date"),
        ("Date of Expiry", rec["expiry_date"], "expiry_date"),
        ("Gender", rec["gender"], "gender"),
    )
    y = 152
    for label, value, fld in rows:
        c.text((320, y), label, f_l, (98, 102, 112))
        use_rtl = rtl and fld in ("full_name", "father_name")
        c.text((320, y + 22), str(value), f_rtl24 if use_rtl else f_bold24, INK,
               rtl=use_rtl, field_name=fld)
        y += 62
    return c


# --------------------------------------------------------------------- forms

def kv_form(rec: dict, rng: random.Random) -> Canvas:
    reg, bold = rng.choice(latin_families())
    c = Canvas(1240, 1754, rng)
    f_t = font(bold, 34)
    f_l = font(reg, 18)
    f_v = font(reg, 20)
    boxed = rng.random() < 0.5

    c.text((620, 90), "APPLICATION FOR REGISTRATION", f_t, INK, anchor="ma")
    c.line((90, 150), (1150, 150), RULE, width=2)

    y = 210
    for label, value in rec["pairs"].items():
        c.text((110, y), label, f_l, MUTED)
        if boxed:
            c.rect((470, y - 10, 1140, y + 36), outline=(190, 192, 200))
            c.text((490, y + 2), str(value), f_v, INK, field_name=label)
        else:
            c.text((470, y + 2), str(value), f_v, INK, field_name=label)
            c.line((470, y + 34), (1140, y + 34), (206, 208, 216))
        y += 74

    c.text((110, y + 60), "Signature", f_l, MUTED)
    c.line((110, y + 96), (500, y + 96), RULE)
    return c
