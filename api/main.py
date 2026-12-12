"""FastAPI service.

    uvicorn api.main:app --reload

Endpoints are thin: the graph does the work, and this layer only handles file
intake, temp-file lifetime, and shaping the response. `/health` reports real
capability detection rather than a hardcoded "ok", so a deployment that is
missing its VLM key says so instead of quietly degrading.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from docai import __version__
from docai.config import capabilities, settings
from docai.graph import process
from docai.ocr.registry import available_engines
from docai.rules import engine as rule_engine
from docai.schemas import DocType, PipelineResult, Script

app = FastAPI(
    title="Agentic Document AI Pipeline",
    version=__version__,
    description=(
        "Multi-agent document intelligence: ingestion, OCR routing, structured "
        "extraction, and explainable forgery flagging."
    ),
)

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MAX_BYTES = 25 * 1024 * 1024


@app.get("/health")
def health() -> dict:
    caps = capabilities()
    return {
        "status": "ok",
        "version": __version__,
        "ocr_engines": available_engines(),
        "capabilities": caps.as_dict(),
        "policy": {
            "confidence_threshold": settings().confidence_threshold,
            "ocr_retry_threshold": settings().ocr_retry_threshold,
            "max_retries": settings().max_retries,
            "reject_below": rule_engine.REJECT_BELOW,
            "review_below": rule_engine.REVIEW_BELOW,
        },
    }


def _serialise(result: PipelineResult) -> dict:
    payload = result.model_dump(mode="json")
    # The raw image never leaves the process; the OCR blocks are large and only
    # useful for debugging, so they are opt-in via /process?include_blocks=true.
    payload["explanation"] = (
        rule_engine.explain(result.validation) if result.validation else "no validation run"
    )
    return payload


@app.post("/process")
async def process_document(
    file: UploadFile = File(...),
    doc_type: DocType | None = Query(None, description="Skip type classification"),
    script: Script | None = Query(None, description="Skip script detection"),
    use_llm: bool = Query(True, description="Use LLM extraction when a key is configured"),
    include_blocks: bool = Query(False, description="Include raw OCR blocks"),
) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported file type {suffix!r}; expected one of {sorted(ALLOWED_SUFFIXES)}",
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="docai-"))
    tmp_path = tmp_dir / (file.filename or "upload").replace("/", "_")
    try:
        size = 0
        with tmp_path.open("wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(status_code=413,
                                        detail=f"file exceeds {MAX_BYTES // 1024 // 1024} MB")
                fh.write(chunk)

        result = process(tmp_path, doc_id=tmp_path.stem,
                         script_hint=script, doc_type_hint=doc_type, prefer_llm=use_llm)
        payload = _serialise(result)
        if not include_blocks and payload.get("ocr"):
            payload["ocr"]["blocks"] = []
        return JSONResponse(payload)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/validate-fields")
def validate_fields(payload: dict) -> dict:
    """Run only the semantic rules over fields supplied by the caller.

    Useful when extraction happened elsewhere and only the anomaly layer is
    wanted. No image, so no pixel forensics - the response says which check
    families ran.
    """
    from docai.agents.validation import _semantic_flags
    from docai.schemas import Extraction, FormFields, IDCardFields, InvoiceFields

    kind = DocType(payload.get("doc_type", "invoice"))
    fields = payload.get("fields", {})
    ex = Extraction(doc_type=kind, method="caller-supplied")
    try:
        if kind is DocType.INVOICE:
            ex.invoice = InvoiceFields(**fields)
        elif kind is DocType.ID_CARD:
            ex.id_card = IDCardFields(**fields)
        elif kind is DocType.FORM:
            ex.form = FormFields(pairs={str(k): str(v) for k, v in fields.items()})
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"fields do not match schema: {exc}") from exc

    flags, checks = _semantic_flags(ex, payload.get("text", ""))
    validation = rule_engine.summarise(flags, checks)
    return {
        "validation": validation.model_dump(mode="json"),
        "explanation": rule_engine.explain(validation),
        "families_run": ["semantic"],
        "note": "no image supplied, so pixel forensics and provenance checks were skipped",
    }
