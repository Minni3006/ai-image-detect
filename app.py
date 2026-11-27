"""
app.py
Streamlit dashboard for "A Deep Learning Framework for Detecting AI-Generated Images".

Layout:
  Sidebar  — brand, navigation, system status (actual model state + device)
  Header   — title, subtitle, model status, light/dark theme toggle
  Pages    — Dashboard · Image Analysis · Model Performance ·
             Prediction History · About the Model · About Project

Run with:
    streamlit run app.py

Optional URL parameters: ?page=analysis&theme=dark
"""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.inference import describe_device, select_device
    from src.ui import pages
    from src.ui.components import esc, html, icon
    from src.ui.theme import build_css
except ImportError as exc:  # missing dependency — show a clear message instead of a stack trace
    st.error(f"A required package is missing: **{exc.name or exc}**.\n\n"
             "Install the dependencies with:  `pip install -r requirements.txt`")
    st.stop()

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="auto",
)

NAV = [
    ("dashboard", "🏠  Dashboard"),
    ("analysis", "🔍  Image Analysis"),
    ("batch", "📁  Batch Screening"),
    ("compare", "⚖️  Compare Images"),
    ("robustness", "🧪  Robustness Lab"),
    ("performance", "📊  Model Performance"),
    ("history", "📜  Prediction History"),
    ("model", "🧠  About the Model"),
    ("project", "ℹ️  About Project"),
]
PAGE_KEYS = [k for k, _ in NAV]

# ── Session defaults (URL parameters allow direct links / demo bookmarks) ─────
qp = st.query_params
if "page" not in st.session_state:
    st.session_state.page = qp.get("page") if qp.get("page") in PAGE_KEYS else "dashboard"
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = qp.get("theme") == "dark"
st.session_state.setdefault("save_history", True)
st.session_state.setdefault("analysis", None)


def go_to(page: str) -> None:
    st.session_state.page = page
    st.query_params["page"] = page


def _on_theme_change() -> None:
    st.query_params["theme"] = "dark" if st.session_state.dark_mode else "light"


# ── Theme (one stylesheet, tokens for the selected theme) ─────────────────────
st.markdown(build_css(st.session_state.dark_mode), unsafe_allow_html=True)

detector, load_error = pages.get_detector()
if detector is not None:
    device_info = describe_device(detector.device)
else:
    device_info = describe_device(select_device())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    html(f"""<div class="brand"><div class="brand-logo">{icon('logo', 22)}</div>
    <div><div class="brand-name">AI Image Detector</div>
    <div class="brand-sub">ResNet-18 · CIFAKE</div></div></div>
    <div class="nav-caption">Navigation</div>""")
    for key, label in NAV:
        st.button(label, key=f"nav_{key}", on_click=go_to, args=(key,), width="stretch",
                  type="primary" if st.session_state.page == key else "secondary")

    if detector is not None:
        status_row = '<span class="dot dot-ok"></span>Model Ready'
    else:
        status_row = '<span class="dot dot-bad"></span>Model Unavailable'
    dev_dot = "dot-ok" if device_info["type"] == "cuda" else "dot-cpu"
    dev_text = (f"GPU: {esc(device_info['name'])}" if device_info["type"] == "cuda" else "CPU Mode")
    html(f"""<div class="sys-card"><div class="sys-title">System Status</div>
    <div class="sys-row">{status_row}</div>
    <div class="sys-row"><span class="dot {dev_dot}"></span>{dev_text}</div>
    <div class="sys-detail">{esc(device_info['detail'])}</div></div>""")
    if detector is not None:
        for notice in detector.notices:
            html(f'<div class="stat-sub" style="margin-top:.6rem;">{esc(notice)}</div>')

# ── Header ────────────────────────────────────────────────────────────────────
left, right = st.columns([5, 2], vertical_alignment="center")
with left:
    html("""<div class="app-header"><div class="app-title">AI Image Detector</div>
    <div class="app-subtitle">Deep Learning-Based Detection of Real and AI-Generated Images</div></div>""")
with right:
    a, b = st.columns([3, 2], vertical_alignment="center")
    with a:
        pill = ('<span class="dot dot-ok"></span>Model Ready' if detector is not None
                else '<span class="dot dot-bad"></span>Model Unavailable')
        html(f'<div style="text-align:right;"><span class="status-pill">{pill}</span></div>')
    with b:
        st.toggle("Dark", key="dark_mode", on_change=_on_theme_change)
html('<hr class="header-rule">')

# ── Router ────────────────────────────────────────────────────────────────────
page = st.session_state.page
if page != "analysis":
    # The uploader widget is not rendered on other pages, so its state resets.
    st.session_state.uploader_had_file = False

if page == "dashboard":
    pages.render_dashboard(go_to)
elif page == "analysis":
    pages.render_analysis(detector, load_error)
elif page == "batch":
    pages.render_batch(detector, load_error)
elif page == "compare":
    pages.render_comparison(detector, load_error)
elif page == "robustness":
    pages.render_robustness(detector, load_error)
elif page == "performance":
    pages.render_performance()
elif page == "history":
    pages.render_history()
elif page == "model":
    pages.render_about_model(detector, load_error)
else:
    pages.render_about_project()
