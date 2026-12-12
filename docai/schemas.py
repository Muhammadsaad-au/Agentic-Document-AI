"""Typed contracts shared by every agent, the API and the eval harness."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocType(str, Enum):
    INVOICE = "invoice"
    FORM = "form"
    ID_CARD = "id_card"
    UNKNOWN = "unknown"


class Script(str, Enum):
    LATIN = "latin"
    ARABIC = "arabic"   # covers Urdu (Naskh/Nastaliq) and Arabic
    MIXED = "mixed"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Decision(str, Enum):
    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


# --------------------------------------------------------------------------- OCR

class TextBlock(BaseModel):
    text: str
    confidence: float = 1.0
    # box as (x0, y0, x1, y1) in pixels of the *preprocessed* image
    box: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


class OCRResult(BaseModel):
    engine: str
    blocks: list[TextBlock] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def text(self) -> str:
        """Reading-order text, with within-row direction chosen by script."""
        return self.reading_order()

    def reading_order(self, rtl: bool | None = None) -> str:
        """Group blocks into visual rows, then order within each row.

        `rtl` controls the within-row direction; left unset it is detected from
        the text itself.

        This is not a cosmetic detail. Ordering every row left-to-right is
        simply wrong for Arabic script, and because the same function builds
        both the corpus ground truth and the pipeline's output, the error
        cancelled out on Latin and did not on Urdu. It made a correct Urdu
        transcription score CER 0.30 purely for emitting "label: value" in
        reading order where the ground truth had "value :label" - i.e. the
        Tier-2 benchmark was measuring word-order convention, not recognition.
        """
        if not self.blocks:
            return ""
        if rtl is None:
            from docai.scriptid import Script as _S  # noqa: PLC0415
            from docai.scriptid import detect_from_text  # noqa: PLC0415

            joined = " ".join(b.text for b in self.blocks)
            rtl = detect_from_text(joined)[0] is _S.ARABIC

        heights = [max(1, b.box[3] - b.box[1]) for b in self.blocks]
        tol = max(6.0, (sum(heights) / len(heights)) * 0.6)
        rows: list[list[TextBlock]] = []
        for b in sorted(self.blocks, key=lambda b: b.cy):
            if rows and abs(rows[-1][0].cy - b.cy) <= tol:
                rows[-1].append(b)
            else:
                rows.append([b])
        return "\n".join(
            " ".join(b.text for b in sorted(row, key=lambda b: b.box[0], reverse=bool(rtl)))
            for row in rows
        )

    @property
    def mean_confidence(self) -> float:
        if not self.blocks:
            return 0.0
        return sum(b.confidence for b in self.blocks) / len(self.blocks)


# ------------------------------------------------------------------- Extraction

class LineItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class InvoiceFields(BaseModel):
    invoice_no: str | None = None
    issue_date: str | None = None      # ISO-8601 where recoverable
    due_date: str | None = None
    vendor_name: str | None = None
    buyer_name: str | None = None
    currency: str | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    tax_id: str | None = None


class IDCardFields(BaseModel):
    full_name: str | None = None
    father_name: str | None = None
    id_number: str | None = None       # CNIC-style 13 digit
    date_of_birth: str | None = None
    issue_date: str | None = None
    expiry_date: str | None = None
    gender: str | None = None


class FormFields(BaseModel):
    pairs: dict[str, str] = Field(default_factory=dict)


class Extraction(BaseModel):
    doc_type: DocType = DocType.UNKNOWN
    method: str = "unknown"               # "llm:groq" | "layout-parser" | ...
    invoice: InvoiceFields | None = None
    id_card: IDCardFields | None = None
    form: FormFields | None = None
    field_confidence: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0

    def payload(self) -> dict[str, Any]:
        for obj in (self.invoice, self.id_card, self.form):
            if obj is not None:
                return obj.model_dump()
        return {}


# ------------------------------------------------------------------- Validation

class Flag(BaseModel):
    """A single, human-readable reason the document looks wrong.

    `weight` is how much this flag pushes the document toward rejection; the
    rule engine combines weights rather than emitting a black-box score.
    """
    code: str
    severity: Severity
    message: str
    weight: float = 0.0
    evidence: dict[str, Any] = Field(default_factory=dict)
    detector: str = "rule"                # "rule" | "forensic" | "arithmetic"


class Validation(BaseModel):
    flags: list[Flag] = Field(default_factory=list)
    authenticity_score: float = 1.0       # 1.0 = no evidence of tampering
    decision: Decision = Decision.ACCEPT
    checks_run: list[str] = Field(default_factory=list)
    #: Raw detector readings, recorded whether or not they crossed a
    #: threshold. The eval harness sweeps thresholds over these, so they
    #: must be present on clean documents too.
    metrics: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def is_suspect(self) -> bool:
        return self.decision is not Decision.ACCEPT


# ------------------------------------------------------------------ Graph state

class Provenance(BaseModel):
    source_path: str | None = None
    sha256: str | None = None
    width: int = 0
    height: int = 0
    deskew_deg: float = 0.0
    upscaled: bool = False
    operations: list[str] = Field(default_factory=list)
    exif_present: bool = False


class AgentTrace(BaseModel):
    agent: str
    status: Literal["ok", "retry", "error", "skipped"] = "ok"
    latency_ms: float = 0.0
    detail: str = ""


class PipelineResult(BaseModel):
    doc_id: str
    doc_type: DocType = DocType.UNKNOWN
    script: Script = Script.UNKNOWN
    provenance: Provenance = Field(default_factory=Provenance)
    ocr: OCRResult | None = None
    extraction: Extraction | None = None
    validation: Validation | None = None
    decision: Decision = Decision.REVIEW
    confidence: float = 0.0
    needs_human_review: bool = False
    retries: int = 0
    trace: list[AgentTrace] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    total_latency_ms: float = 0.0
