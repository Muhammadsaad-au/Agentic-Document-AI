"""Streamlit demo.

    streamlit run ui/app.py

Built around the claim the project actually makes: not "this document scores
0.31" but "here is each thing that looks wrong, what produced that finding,
and where on the page it is".
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docai.config import CORPUS, capabilities  # noqa: E402
from docai.forensics import ela  # noqa: E402
from docai.graph import process  # noqa: E402
from docai.ocr.registry import available_engines  # noqa: E402
from docai.rules import engine as rule_engine  # noqa: E402
from docai.schemas import Decision, Script  # noqa: E402

st.set_page_config(page_title="Agentic Document AI", page_icon="!", layout="wide")

# --------------------------------------------------------------------- theme
# `.streamlit/config.toml` sets dark as the app's starting theme. This block
# re-skins at runtime so the sidebar toggle actually changes something, and so
# the severity badges stay legible in both: a badge painted for a light page
# is unreadable on a dark one, which is the usual way hand-rolled palettes
# break when a theme flips.

PALETTES = {
    "dark": {
        "bg": "#12160F", "panel": "#191E15", "panel2": "#232A1E",
        "text": "#E6EADD", "muted": "#9AA391", "rule": "#333B2C",
        "severity": {
            "high":   ("#FFD9DD", "#5C1620"),
            "medium": ("#F6E2B8", "#4A3410"),
            "low":    ("#CFE0F5", "#17304C"),
            "info":   ("#DCE2D4", "#2A3124"),
        },
        "decision": {
            Decision.ACCEPT: ("Accepted", "#C6EBD3", "#143A28"),
            Decision.REVIEW: ("Held for review", "#F6E2B8", "#4A3410"),
            Decision.REJECT: ("Rejected", "#FFD9DD", "#5C1620"),
        },
    },
    "light": {
        "bg": "#E9EDE4", "panel": "#F4F6EF", "panel2": "#DFE4D8",
        "text": "#191E17", "muted": "#5D6659", "rule": "#C0C8B7",
        "severity": {
            "high":   ("#7F1D1D", "#F5D9DC"),
            "medium": ("#78350F", "#F6E6C0"),
            "low":    ("#1E3A5F", "#D3E2F3"),
            "info":   ("#3B4235", "#DFE4D8"),
        },
        "decision": {
            Decision.ACCEPT: ("Accepted", "#14512F", "#D3E8DA"),
            Decision.REVIEW: ("Held for review", "#78350F", "#F6E6C0"),
            Decision.REJECT: ("Rejected", "#7F1D1D", "#F5D9DC"),
        },
    },
}


def apply_theme(dark: bool) -> dict:
    """Paint the app for the chosen theme and return its palette."""
    p = PALETTES["dark" if dark else "light"]
    st.markdown(
        f"""<style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background: {p["bg"]}; color: {p["text"]};
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stSidebar"] {{
            background: {p["panel"]}; border-right: 1px solid {p["rule"]};
        }}
        [data-testid="stSidebar"] * , .stApp p, .stApp li,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: {p["text"]}; }}
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stCaptionContainer"] * {{ color: {p["muted"]}; }}
        [data-testid="stMetric"], .stTabs [data-baseweb="tab-panel"] pre,
        .stApp [data-testid="stExpander"] {{
            background: {p["panel"]}; border: 1px solid {p["rule"]};
            border-radius: 4px;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{ color: {p["text"]}; }}
        .stApp code, .stApp pre {{ background: {p["panel2"]}; color: {p["text"]}; }}
        .stApp hr {{ border-color: {p["rule"]}; }}
        </style>""",
        unsafe_allow_html=True,
    )
    return p


@st.cache_data(show_spinner=False)
def load_corpus_index() -> list[dict]:
    path = CORPUS / "manifest.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def draw_regions(image: np.ndarray, flags) -> np.ndarray:
    canvas = image.copy()
    for flag in flags:
        regions = flag.evidence.get("regions") or []
        for pair in flag.evidence.get("pairs") or []:
            regions.extend(pair if isinstance(pair, (list, tuple)) else [pair])
        for box in regions:
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                continue
            x0, y0, x1, y1 = (int(v) for v in box)
            colour = (60, 60, 220) if flag.severity.value == "high" else (40, 150, 240)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, 3)
    return canvas


def badge(text: str, fg: str, bg: str, size: str = "0.85rem") -> str:
    return (f"<span style='background:{bg};color:{fg};padding:2px 10px;"
            f"border-radius:10px;font-size:{size};font-weight:600'>{text}</span>")


# ------------------------------------------------------------------- sidebar

st.sidebar.title("Agentic Document AI")

dark = st.sidebar.toggle("Dark theme", value=True, key="dark_theme",
                         help="Streamlit's own menu can also switch themes")
PALETTE = apply_theme(dark)

caps = capabilities()
st.sidebar.caption("Live capability detection")
for name, ok in available_engines().items():
    st.sidebar.write(f"{'OK' if ok else '--'}  OCR `{name}`")
st.sidebar.write(f"{'OK' if (caps.llm_groq or caps.llm_gemini) else '--'}  LLM extraction")
if caps.notes:
    with st.sidebar.expander("Environment notes"):
        for note in caps.notes:
            st.write(f"- {note}")

use_llm = st.sidebar.toggle("Use LLM extraction when available", value=True)

st.sidebar.divider()
corpus = load_corpus_index()
source = st.sidebar.radio("Document source", ["Sample from corpus", "Upload"], index=0)

selected_path: Path | None = None
truth: dict | None = None

if source == "Sample from corpus":
    if not corpus:
        st.sidebar.warning("No corpus. Run `python -m docai.data.build_corpus` first.")
    else:
        # Language first, then type. The other way round hides Tier 2
        # entirely: the type list is alphabetical, so it opens on "form",
        # forms exist only in Tier 1, and the tier selector then collapses to
        # a single option with no hint that Urdu documents exist at all.
        tiers = sorted({r["tier"] for r in corpus})
        tier = st.sidebar.selectbox(
            "Language", tiers,
            format_func=lambda t: "Tier 1 - English" if t == 1 else "Tier 2 - Urdu (Naskh)",
        )
        pool = [r for r in corpus if r["tier"] == tier]

        kinds = sorted({r["doc_type"] for r in pool})
        kind = st.sidebar.selectbox("Type", kinds)
        pool = [r for r in pool if r["doc_type"] == kind]

        if tier == 2:
            if caps.vlm_gemini or caps.vlm_openai:
                st.sidebar.info(
                    "Urdu routes to a vision model. Each document is one metered "
                    "API call (~30 s).",
                    icon=None,
                )
            else:
                st.sidebar.warning(
                    "No vision-LLM key active, so Urdu falls back to a Latin "
                    "recognition model. Expect unreadable output - that is the "
                    "point of ADR-0001, not a bug. The result will be held for "
                    "review rather than accepted.",
                    icon=None,
                )

        show_truth = st.sidebar.checkbox("Reveal ground-truth label", value=False)
        labels = [
            f"{r['doc_id']} - {r['capture']}" + (
                f" [{r['tamper']['label']}]" if show_truth else "")
            for r in pool
        ]
        idx = st.sidebar.selectbox("Document", range(len(pool)),
                                   format_func=lambda i: labels[i]) if pool else None
        if idx is not None:
            truth = pool[idx]
            selected_path = CORPUS / truth["image"]
else:
    upload = st.sidebar.file_uploader("Image", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"])
    if upload is not None:
        tmp = Path(tempfile.mkdtemp(prefix="docai-ui-")) / upload.name
        tmp.write_bytes(upload.getvalue())
        selected_path = tmp

run = st.sidebar.button("Process document", type="primary", use_container_width=True,
                        disabled=selected_path is None)

# ---------------------------------------------------------------------- body

st.title("Document intelligence with explainable forgery flagging")
st.caption(
    "Five agents on a LangGraph state machine: ingestion, OCR routing, structured "
    "extraction, rule-based validation, and an orchestrator that escalates what it "
    "cannot vouch for."
)

if selected_path is None:
    st.info("Pick a sample document or upload one to begin.")
    st.stop()

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("Input")
    st.image(str(selected_path), use_container_width=True)
    if truth:
        st.caption(f"`{truth['doc_id']}` - {truth['template']} template, "
                   f"{truth['capture']} capture")

if not run:
    st.stop()

# When the corpus already tells us the script, say so. Otherwise the agent
# has to read the page with the local engine first just to discover it cannot
# read it - about 10 s of wasted work on every Urdu document.
hint = Script.ARABIC if (truth and truth.get("script") == "arabic") else None

with st.spinner("Running the pipeline..."):
    result = process(selected_path, script_hint=hint, prefer_llm=use_llm)

with right:
    label, fg, bg = PALETTE["decision"][result.decision]
    st.markdown(
        f"### {badge(label, fg, bg, '1rem')} &nbsp; confidence {result.confidence:.2f}",
        unsafe_allow_html=True,
    )
    if truth:
        actually = truth["tamper"]["label"]
        flagged = result.decision is not Decision.ACCEPT
        correct = flagged == (actually == "tampered")
        st.caption(
            f"Ground truth: **{actually}**"
            + (f" ({truth['tamper']['kind']})" if truth["tamper"]["kind"] else "")
            + f" - prediction {'agrees' if correct else 'DISAGREES'}"
        )

    a, b, c, d = st.columns(4)
    a.metric("Doc type", result.doc_type.value)
    b.metric("Script", result.script.value)
    c.metric("OCR conf", f"{result.ocr.mean_confidence:.2f}" if result.ocr else "-")
    d.metric("Latency", f"{result.total_latency_ms / 1000:.1f}s")

    st.subheader("Why this decision")
    if result.validation and result.validation.flags:
        for flag in result.validation.flags:
            fg, bg = PALETTE["severity"].get(flag.severity.value,
                                             PALETTE["severity"]["info"])
            st.markdown(
                f"{badge(flag.severity.value.upper(), fg, bg)} &nbsp;"
                f"**{flag.code}** &nbsp;<code>{flag.detector}</code> &nbsp;"
                f"<small>weight {flag.weight:.2f}</small><br>{flag.message}",
                unsafe_allow_html=True,
            )
            if flag.evidence:
                with st.expander("Evidence"):
                    st.json(flag.evidence)
    else:
        st.success(
            f"No anomalies across {len(result.validation.checks_run) if result.validation else 0} checks."
        )

tab_fields, tab_trace, tab_forensics, tab_ocr = st.tabs(
    ["Extracted fields", "Agent trace", "Forensics", "OCR text"]
)

with tab_fields:
    if result.extraction:
        st.caption(f"Method: `{result.extraction.method}`")
        payload = result.extraction.payload()
        items = payload.pop("line_items", None)
        st.json(payload)
        if items:
            st.caption("Line items")
            st.dataframe(items, use_container_width=True)
        if truth:
            with st.expander("Ground truth"):
                st.json(truth["fields"])
    else:
        st.warning("Extraction did not run.")

with tab_trace:
    for step in result.trace:
        st.markdown(f"**{step.agent}** &nbsp;`{step.status}`&nbsp; "
                    f"<small>{step.latency_ms:.0f} ms</small>", unsafe_allow_html=True)
        st.caption(step.detail)
    if result.provenance.operations:
        st.caption("Ingestion operations: " + ", ".join(result.provenance.operations))
    if result.errors:
        st.error("\n".join(result.errors))

with tab_forensics:
    image = cv2.imread(str(selected_path))
    if image is None:
        st.warning("Could not re-read the image for forensic display.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Flagged regions")
            annotated = draw_regions(image, result.validation.flags if result.validation else [])
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col_b:
            st.caption("Error Level Analysis")
            st.image(cv2.cvtColor(ela.heatmap_png(image), cv2.COLOR_BGR2RGB),
                     use_container_width=True)
        st.caption(
            "Bright ELA regions are *suggestive*, not conclusive - sharp edges and "
            "saturated fills produce them innocently. The rule engine weights this "
            "signal low for exactly that reason."
        )
        if result.validation and result.validation.metrics:
            st.json(result.validation.metrics)

with tab_ocr:
    if result.ocr:
        st.caption(f"Engine `{result.ocr.engine}` - {len(result.ocr.blocks)} blocks "
                   f"in {result.ocr.latency_ms:.0f} ms")
        st.text(result.ocr.text)
    else:
        st.warning("No OCR output.")

st.divider()
st.caption(rule_engine.explain(result.validation) if result.validation else "")
