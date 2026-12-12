"""Deterministic fake vocabulary. No faker dependency, no network."""
from __future__ import annotations

EN_VENDORS = [
    "Northwind Traders Ltd", "Acme Industrial Supply", "Brightpath Logistics",
    "Calder & Sons Hardware", "Vertex Office Systems", "Ironwood Freight Co",
    "Blue Harbour Services", "Meridian Print House", "Kestrel Components",
    "Lambda Technical Services", "Orchard Lane Catering", "Summit Fabrication",
]
EN_BUYERS = [
    "Halcyon Media Group", "Peterson Dental Clinic", "Riverbend Construction",
    "Ashford Legal LLP", "Nimbus Software Inc", "Greenfield Academy",
    "Stonebridge Property", "Tapestry Retail Ltd", "Corvus Analytics",
]
EN_ITEMS = [
    ("A4 copier paper, 80gsm, box of 5 reams", "box"),
    ("Toner cartridge, black, high-yield", "unit"),
    ("Ergonomic task chair, mesh back", "unit"),
    ("Cat6 patch cable, 2m, grey", "unit"),
    ("Site survey and preliminary report", "hour"),
    ("Steel bracket, 40mm, galvanised", "unit"),
    ("Courier service, next-day, zone 2", "shipment"),
    ("Annual maintenance, HVAC unit", "unit"),
    ("Safety gloves, nitrile, size L", "pack"),
    ("Consulting retainer, tier 2", "month"),
    ("LED panel light, 600x600, 40W", "unit"),
    ("Document scanning, per 1000 pages", "batch"),
]
EN_CITIES = ["Manchester", "Bristol", "Leeds", "Sheffield", "Cardiff", "Glasgow"]

UR_VENDORS = [
    "احمد ٹریڈرز", "الفلاح انٹرپرائزز", "نیو ماڈل سٹیشنری",
    "پاک سٹیل ورکس", "شاہین ٹرانسپورٹ", "رحمان برادرز",
    "کریم پرنٹنگ پریس", "الحمد الیکٹرانکس",
]
UR_BUYERS = [
    "میڈیا ہاؤس لمیٹڈ", "گرین فیلڈ سکول", "شفا کلینک",
    "سٹون برج پراپرٹی", "نیشنل کنسٹرکشن", "عثمان لاء چیمبرز",
]
UR_ITEMS = [
    "اے فور کاغذ، ایک ڈبہ",
    "ٹونر کارتوس، سیاہ",
    "دفتری کرسی",
    "بجلی کا پینل، چالیس واٹ",
    "نقل و حمل کی خدمات",
    "سالانہ مرمت کا معاہدہ",
    "حفاظتی دستانے، ایک درجن",
    "لوہے کا بریکٹ",
]
UR_CITIES = ["لاہور", "کراچی", "اسلام آباد", "پشاور", "ملتان", "فیصل آباد"]

UR_NAMES = [
    "محمد اسلم", "فاطمہ بی بی", "عبد الرحمن", "عائشہ صدیقہ",
    "طارق محمود", "زینب خان", "علی حسن", "نادیہ پرویز",
]
EN_NAMES = [
    "Daniel Whitfield", "Priya Raghunathan", "Marcus Oyelaran", "Elena Kovacs",
    "Samuel Adeyemi", "Hannah Brightwell", "Omar Haddad", "Grace Lindqvist",
]

UR_LABELS = {
    "invoice": "رسید",
    "invoice_no": "رسید نمبر",
    "date": "تاریخ",
    "due_date": "آخری تاریخ",
    "vendor": "فروخت کنندہ",
    "buyer": "خریدار",
    "description": "تفصیل",
    "qty": "تعداد",
    "unit_price": "فی یونٹ",
    "amount": "رقم",
    "subtotal": "میزان",
    "tax": "ٹیکس",
    "total": "کل رقم",
    "currency": "روپے",
    "tax_id": "ٹیکس نمبر",
}

FORM_FIELDS_EN = [
    ("Applicant Name", "name"), ("Date of Birth", "date"), ("National ID", "cnic"),
    ("Email Address", "email"), ("Telephone", "phone"), ("Street Address", "address"),
    ("City", "city"), ("Postal Code", "postcode"), ("Employer", "company"),
    ("Position Held", "job"), ("Annual Income", "money"), ("Date Signed", "date"),
]
JOBS = ["Site Supervisor", "Staff Nurse", "Data Analyst", "Warehouse Lead",
        "Account Manager", "Electrician", "Lecturer", "Quantity Surveyor"]
