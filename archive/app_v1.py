"""
app.py
Professional Streamlit web application for the AI-Generated Image Detector.

Sections:
  Home          — project overview and key metrics
  Detect        — image upload and prediction
  How It Works  — pipeline explanation
  Results       — official CIFAKE baseline metrics
  About         — limitations and research context

Run with:
    streamlit run app.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CFG, DEVICE
from src.predict import predict_image

# ── Paths ─────────────────────────────────────────────────────────────────────
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "test_metrics.json"
CM_PATH      = PROJECT_ROOT / "results" / "figures" / "confusion_matrix.png"
ROC_PATH     = PROJECT_ROOT / "results" / "figures" / "roc_curve.png"


@st.cache_data
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {}


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Generated Image Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Theme-aware CSS ───────────────────────────────────────────────────────────
# CSS custom properties are defined for both light and dark themes.
# Streamlit sets data-theme="light" or data-theme="dark" on <html>
# when the user switches via the Settings menu.
# All custom components reference var(--X) so they respond automatically.
st.markdown("""
<style>

/* ════════════════════════════════════════════════
   LIGHT THEME TOKENS
   Applied when Streamlit sets data-theme="light"
   ════════════════════════════════════════════════ */
[data-theme="light"],
:root {
    --bg:              #f5f7fa;
    --surface:         #ffffff;
    --surface-2:       #eef1f6;
    --surface-3:       #e4e8f0;
    --border:          #d0d8e4;
    --border-strong:   #b0bcd0;
    --text-primary:    #1a2030;
    --text-secondary:  #4a5a70;
    --text-muted:      #7a8fa8;
    --accent:          #1a5fa0;
    --accent-soft:     #ddeeff;
    --success:         #1a6640;
    --success-bg:      #e8f5ee;
    --success-border:  #5aaa80;
    --danger:          #8a1a1a;
    --danger-bg:       #fdeaea;
    --danger-border:   #cc5555;
    --step-num-bg:     #ddeeff;
    --step-num-color:  #1a5fa0;
    --metric-value:    #1a5fa0;
    --code-bg:         #f0f4f8;
    --shadow:          0 2px 8px rgba(0,0,0,0.08);
}

/* ════════════════════════════════════════════════
   DARK THEME TOKENS
   Applied when Streamlit sets data-theme="dark"
   ════════════════════════════════════════════════ */
[data-theme="dark"] {
    --bg:              #0f1117;
    --surface:         #161b27;
    --surface-2:       #1a2035;
    --surface-3:       #1e2540;
    --border:          #1e2a3a;
    --border-strong:   #2a3a55;
    --text-primary:    #e8eaf0;
    --text-secondary:  #a0b4c8;
    --text-muted:      #6a7f98;
    --accent:          #4a8fd0;
    --accent-soft:     #1a2a40;
    --success:         #52b788;
    --success-bg:      #0d2318;
    --success-border:  #2d6a4f;
    --danger:          #e07070;
    --danger-bg:       #1f0d0d;
    --danger-border:   #7a2020;
    --step-num-bg:     #1e3a5f;
    --step-num-color:  #7ab4e0;
    --metric-value:    #5b9bd5;
    --code-bg:         #0d1117;
    --shadow:          0 2px 12px rgba(0,0,0,0.4);
}

/* ════════════════════════════════════════════════
   BASE
   ════════════════════════════════════════════════ */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--bg) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
.stApp { background-color: var(--bg) !important; }
[data-testid="stHeader"] {
    background: var(--bg) !important;
    border-bottom: 1px solid var(--border);
}
.block-container {
    padding: 1.5rem 2.5rem 4rem 2.5rem;
    max-width: 1200px;
}

/* ════════════════════════════════════════════════
   NAVIGATION
   ════════════════════════════════════════════════ */
.nav-wrap {
    border-bottom: 1px solid var(--border);
    padding-bottom: 1rem;
    margin-bottom: 1.75rem;
}
.nav-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.04em;
}

/* ════════════════════════════════════════════════
   CARDS
   ════════════════════════════════════════════════ */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow);
}
.card-accent {
    background: var(--surface-2);
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    padding: 1.4rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow);
}
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 0.8rem;
    text-align: center;
    box-shadow: var(--shadow);
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--metric-value);
    line-height: 1.1;
}
.metric-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.2rem;
}
.metric-sub {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
}

/* ════════════════════════════════════════════════
   HERO
   ════════════════════════════════════════════════ */
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--text-primary);
    line-height: 1.15;
    margin-bottom: 0.4rem;
}
.hero-sub {
    font-size: 1.1rem;
    color: var(--text-secondary);
    margin-bottom: 1.2rem;
    line-height: 1.6;
}
.hero-desc {
    font-size: 0.95rem;
    color: var(--text-secondary);
    line-height: 1.7;
    max-width: 680px;
}

/* ════════════════════════════════════════════════
   SECTION HEADINGS
   ════════════════════════════════════════════════ */
.section-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.2rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--border);
}
.section-sub {
    font-size: 0.88rem;
    color: var(--text-muted);
    margin-bottom: 1.4rem;
    margin-top: 0.3rem;
}

/* ════════════════════════════════════════════════
   PREDICTION CARDS
   ════════════════════════════════════════════════ */
.pred-real {
    background: var(--success-bg);
    border: 2px solid var(--success-border);
    border-radius: 14px;
    padding: 1.75rem;
    text-align: center;
}
.pred-ai {
    background: var(--danger-bg);
    border: 2px solid var(--danger-border);
    border-radius: 14px;
    padding: 1.75rem;
    text-align: center;
}
.pred-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}
.pred-class-real {
    font-size: 2rem;
    font-weight: 800;
    color: var(--success);
}
.pred-class-ai {
    font-size: 2rem;
    font-weight: 800;
    color: var(--danger);
}
.pred-conf {
    font-size: 1rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
}
.pred-method {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.5rem;
}

/* ════════════════════════════════════════════════
   PROBABILITY BAR
   ════════════════════════════════════════════════ */
.prob-row {
    margin-bottom: 0.8rem;
}
.prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.prob-track {
    background: var(--surface-3);
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
}

/* ════════════════════════════════════════════════
   PIPELINE STEPS
   ════════════════════════════════════════════════ */
.pipeline-step {
    display: flex;
    align-items: flex-start;
    gap: 1rem;
    padding: 0.9rem 1rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 0.6rem;
    box-shadow: var(--shadow);
}
.step-num {
    background: var(--step-num-bg);
    color: var(--step-num-color);
    font-weight: 700;
    font-size: 0.85rem;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.step-text {
    font-size: 0.92rem;
    color: var(--text-primary);
    line-height: 1.5;
}
.step-detail {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
    line-height: 1.5;
}

/* ════════════════════════════════════════════════
   INFO GRID (image details, hardware, etc.)
   ════════════════════════════════════════════════ */
.info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.4rem;
    font-size: 0.88rem;
}
.info-key   { color: var(--text-muted); }
.info-value { color: var(--text-primary); word-break: break-all; }

/* ════════════════════════════════════════════════
   CONFUSION MATRIX CELLS
   ════════════════════════════════════════════════ */
.cm-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.8rem;
    max-width: 480px;
}
.cm-cell {
    border-radius: 8px;
    padding: 0.8rem;
    text-align: center;
}
.cm-cell-good {
    background: var(--success-bg);
    border: 1px solid var(--success-border);
}
.cm-cell-bad {
    background: var(--danger-bg);
    border: 1px solid var(--danger-border);
}
.cm-cell-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
}
.cm-cell-value-good {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--success);
}
.cm-cell-value-bad {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--danger);
}
.cm-cell-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
}

/* ════════════════════════════════════════════════
   BANNER (official results)
   ════════════════════════════════════════════════ */
.banner-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
    margin-bottom: 0.4rem;
}
.banner-sub {
    font-size: 0.82rem;
    color: var(--text-muted);
}

/* ════════════════════════════════════════════════
   CODE / MONOSPACE BLOCKS
   ════════════════════════════════════════════════ */
.mono-block {
    font-size: 0.85rem;
    font-family: 'Consolas', 'Fira Mono', monospace;
    color: var(--text-secondary);
    line-height: 1.9;
    background: var(--code-bg);
    border-radius: 8px;
    padding: 1rem 1.2rem;
}

/* ════════════════════════════════════════════════
   SECTION SUBHEADING
   ════════════════════════════════════════════════ */
.sub-heading {
    font-weight: 700;
    font-size: 1rem;
    color: var(--text-primary);
    margin-bottom: 0.7rem;
    margin-top: 0.2rem;
}

/* ════════════════════════════════════════════════
   FOOTER
   ════════════════════════════════════════════════ */
.footer {
    margin-top: 4rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border);
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    line-height: 1.8;
}

/* ════════════════════════════════════════════════
   STREAMLIT WIDGET OVERRIDES
   Keep these minimal — only fix contrast issues
   ════════════════════════════════════════════════ */

/* File uploader */
[data-testid="stFileUploader"] section {
    background: var(--surface) !important;
    border: 2px dashed var(--border-strong) !important;
    border-radius: 12px !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent) !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* Image border */
[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid var(--border);
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface-2) !important;
    border-radius: 10px 10px 0 0;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-muted) !important;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* Upload placeholder text */
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: var(--text-secondary) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Navigation ────────────────────────────────────────────────────────────────
PAGES = ["🏠 Home", "🔍 Detect", "⚙️ How It Works", "📊 Results", "ℹ️ About"]

if "page" not in st.session_state:
    st.session_state.page = PAGES[0]


def nav_bar() -> None:
    st.markdown('<div class="nav-wrap">', unsafe_allow_html=True)
    cols = st.columns([2] + [1] * len(PAGES))
    with cols[0]:
        st.markdown(
            '<div class="nav-title" style="padding-top:0.4rem;">🔍 AI Image Detector</div>',
            unsafe_allow_html=True,
        )
    for i, p in enumerate(PAGES):
        with cols[i + 1]:
            if st.button(p, key=f"nav_{i}", use_container_width=True):
                st.session_state.page = p
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


nav_bar()
page = st.session_state.page


# ── Cached model loader ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def get_model():
    from src.predict import load_model
    try:
        return load_model()
    except FileNotFoundError:
        return None


# ── Shared render helpers ─────────────────────────────────────────────────────

def _prob_bar(label: str, value: float, fill_color: str = "var(--accent)") -> None:
    """Render a labelled progress bar using CSS variables for the track."""
    pct = value * 100
    st.markdown(
        f"""
        <div class="prob-row">
          <div class="prob-header">
            <span>{label}</span><span><b>{pct:.1f}%</b></span>
          </div>
          <div class="prob-track">
            <div style="width:{pct:.1f}%;background:{fill_color};
                        height:100%;border-radius:999px;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _info_grid(**kwargs) -> str:
    """Return an HTML info-grid string from key=value pairs."""
    rows = "".join(
        f'<span class="info-key">{k}</span>'
        f'<span class="info-value">{v}</span>'
        for k, v in kwargs.items()
    )
    return f'<div class="info-grid">{rows}</div>'


def _image_info_card(result: dict) -> None:
    w    = result.get("image_width",   "—")
    h    = result.get("image_height",  "—")
    mode = result.get("original_mode", "—")
    size = result.get("file_size_kb",  "—")
    st.markdown(
        f"""
        <div class="card" style="padding:1rem 1.2rem;">
          <div class="metric-label" style="margin-bottom:0.6rem;">
            Image Information
          </div>
          {_info_grid(Dimensions=f"{w} × {h} px",
                      Mode=mode,
                      Size=f"{size} KB")}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == PAGES[0]:
    metrics = load_metrics()

    st.markdown("""
    <div style="padding:1.5rem 0 1rem 0;">
      <div class="hero-title">AI-Generated Image Detector</div>
      <div class="hero-sub">
        Deep Learning-Based Detection of Real and AI-Generated Images
      </div>
      <div class="hero-desc">
        Upload any image and our deep-learning model estimates whether it is a
        <b>real photograph</b> or an <b>AI-generated image</b>. Built on a
        ResNet-18 backbone trained with transfer learning on the CIFAKE dataset.
      </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔍  Analyse an Image", type="primary"):
        st.session_state.page = PAGES[1]
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # Metric cards — values from actual test_metrics.json
    acc = metrics.get("test_accuracy",  0.0) * 100
    f1  = metrics.get("test_f1",        0.0) * 100
    auc = metrics.get("test_roc_auc",   0.0) * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val, sub in [
        (c1, "Model",         "ResNet-18",    "Architecture"),
        (c2, "Dataset",       "CIFAKE",       "Training data"),
        (c3, "Test Accuracy", f"{acc:.2f}%",  "Held-out test set"),
        (c4, "F1-Score",      f"{f1:.2f}%",   "Weighted average"),
        (c5, "ROC-AUC",       f"{auc:.2f}%",  "Binary classifier"),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value">{val}</div>
                  <div class="metric-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("""
        <div class="card">
          <div style="font-size:1.25rem;margin-bottom:0.5rem;">🧠 Transfer Learning</div>
          <div class="step-detail">
            ResNet-18 pretrained on ImageNet. The backbone extracts visual
            features; a new 2-class head is trained to distinguish real from
            AI-generated images.
          </div>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("""
        <div class="card">
          <div style="font-size:1.25rem;margin-bottom:0.5rem;">📦 CIFAKE Dataset</div>
          <div class="step-detail">
            100,000 training images (50k real, 50k AI-generated).
            Split: 85k train / 15k val / 20k held-out test.
            All results are from the held-out test set.
          </div>
        </div>
        """, unsafe_allow_html=True)
    with col_c:
        st.markdown("""
        <div class="card">
          <div style="font-size:1.25rem;margin-bottom:0.5rem;">⚠️ Research Prototype</div>
          <div class="step-detail">
            Trained primarily on CIFAKE. Performance on images from generators
            not in the training data may be lower. Results are confidence
            estimates, not definitive proof.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
      AI-Generated Image Detector &nbsp;·&nbsp; ResNet-18 Transfer Learning
      &nbsp;·&nbsp; CIFAKE Dataset &nbsp;·&nbsp; Research Prototype<br>
      Results are model confidence estimates — not definitive proof of image authenticity.
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DETECT
# ══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[1]:
    st.markdown('<div class="section-title">Analyse Your Image</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Upload a JPG, JPEG, PNG, or WEBP image. '
        'The model will estimate whether it is REAL or AI-GENERATED.</div>',
        unsafe_allow_html=True,
    )

    model = get_model()
    if model is None:
        st.warning(
            "⚠️  No trained checkpoint found. Predictions will use the "
            "heuristic fallback (lower reliability). "
            "Run `python src/train.py` to train the model."
        )
    else:
        st.success("✅  Trained ResNet-18 model loaded.")

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drag & drop or browse — JPG · JPEG · PNG · WEBP",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2.5rem;">
          <div style="font-size:2.5rem;margin-bottom:0.5rem;">📂</div>
          <div class="step-text">No image uploaded yet.</div>
          <div class="step-detail" style="margin-top:0.3rem;">
            Supported: JPG &nbsp;|&nbsp; JPEG &nbsp;|&nbsp; PNG &nbsp;|&nbsp; WEBP
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            display_image = Image.open(uploaded_file).convert("RGB")
        except (UnidentifiedImageError, Exception) as e:
            st.error(f"Could not read the uploaded file as an image: {e}")
            st.stop()

        st.markdown("<br>", unsafe_allow_html=True)
        col_img, col_meta = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown('<div class="metric-label" style="margin-bottom:0.4rem;">'
                        'Uploaded Image</div>', unsafe_allow_html=True)
            st.image(display_image, caption=uploaded_file.name,
                     use_container_width=True)

        with col_meta:
            st.markdown('<div class="metric-label" style="margin-bottom:0.4rem;">'
                        'File Details</div>', unsafe_allow_html=True)
            w, h = display_image.size
            size_kb = round(len(uploaded_file.getvalue()) / 1024, 1)
            ext = Path(uploaded_file.name).suffix.upper()
            st.markdown(
                f"""
                <div class="card" style="padding:1rem 1.2rem;">
                  {_info_grid(Filename=uploaded_file.name,
                              Dimensions=f"{w} × {h} px",
                              Size=f"{size_kb} KB",
                              Format=ext)}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if w < 32 or h < 32:
                st.warning(
                    f"⚠️  Very small image ({w}×{h} px). "
                    "Prediction reliability may be reduced."
                )
            if w > 4096 or h > 4096:
                st.info(
                    f"ℹ️  Large image ({w}×{h} px). "
                    "Resized to 224×224 for model inference."
                )

        st.markdown("<br>", unsafe_allow_html=True)
        analyse = st.button("🔍  Analyse Image", type="primary",
                             use_container_width=True)

        if analyse:
            tmp_path = None
            with st.spinner("Running inference…"):
                try:
                    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=suffix
                    ) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    result = predict_image(tmp_path, model=model)
                except (FileNotFoundError, ValueError, RuntimeError) as e:
                    st.error(f"Prediction failed: {e}")
                    st.stop()
                finally:
                    if tmp_path:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass

            st.markdown("<br>")
            st.divider()

            pred_class = result["predicted_class"]
            confidence = result["confidence"]
            prob_real  = result["real_probability"]
            prob_ai    = result["ai_generated_probability"]
            method     = result.get("method", "model")

            card_cls   = "pred-real"  if pred_class == "REAL" else "pred-ai"
            text_cls   = "pred-class-real" if pred_class == "REAL" else "pred-class-ai"
            icon       = "✅" if pred_class == "REAL" else "🤖"

            col_res, col_probs = st.columns([1, 1], gap="large")

            with col_res:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div class="pred-label">Prediction</div>
                      <div class="{text_cls}">{icon} {pred_class}</div>
                      <div class="pred-conf">
                        Model confidence: <b>{confidence*100:.1f}%</b>
                      </div>
                      <div class="pred-method">
                        Detection source: {method.upper()}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for w_msg in result.get("image_warnings", []):
                    st.warning(f"⚠️  {w_msg}")

            with col_probs:
                st.markdown(
                    '<div class="metric-label" style="margin-bottom:0.7rem;">'
                    'Estimated Probabilities</div>',
                    unsafe_allow_html=True,
                )
                # Use fixed semantic colours for the bar fills so they remain
                # readable in both themes (green for REAL, red for AI-GENERATED)
                _prob_bar("✅ REAL",          prob_real, "var(--success)")
                _prob_bar("🤖 AI-GENERATED",  prob_ai,   "var(--danger)")
                st.markdown("<br>", unsafe_allow_html=True)
                _image_info_card(result)

            st.markdown("<br>", unsafe_allow_html=True)

            with st.expander("🔬  Research Mode — detailed output"):
                st.markdown(
                    f"""
                    <div class="mono-block">
                    Model &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: ResNet-18<br>
                    Dataset &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: CIFAKE<br>
                    Input resolution : 224 × 224<br>
                    Classes &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: REAL (0) / AI-GENERATED (1)<br>
                    Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {result.get("device", "—")}<br>
                    Method &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {method}<br>
                    <br>
                    prob_real &nbsp;&nbsp;&nbsp;&nbsp;: {prob_real:.6f}<br>
                    prob_ai &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {prob_ai:.6f}<br>
                    confidence &nbsp;&nbsp;&nbsp;: {confidence:.6f}<br>
                    predicted_index : {result.get("predicted_index")}<br>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.info(
                "**Disclaimer** — Model confidence is an estimate, not definitive "
                "proof of image authenticity. This model was trained primarily on "
                "CIFAKE. Performance on images from generators not represented in "
                "the training data may be lower. Do not use this tool as the sole "
                "basis for any decision."
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[2]:
    st.markdown('<div class="section-title">How It Works</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">'
        'A step-by-step walkthrough of the inference pipeline.'
        '</div>',
        unsafe_allow_html=True,
    )

    steps = [
        ("1", "Image Upload",
         "User uploads a JPG, JPEG, PNG, or WEBP image via the browser.",
         "Any resolution, colour mode, or file size within limits is accepted."),
        ("2", "Validation & Conversion",
         "The image is validated and converted to RGB.",
         "EXIF orientation is corrected. RGBA images are composited onto a white "
         "background. Grayscale and palette images are converted to 3-channel RGB."),
        ("3", "Resize & Normalise",
         "The image is resized to 256 px, centre-cropped to 224 × 224 px.",
         "Pixel values are normalised using ImageNet mean [0.485, 0.456, 0.406] "
         "and std [0.229, 0.224, 0.225] — matching the statistics used during training."),
        ("4", "Feature Extraction",
         "ResNet-18 processes the 224 × 224 tensor through 17 convolutional layers.",
         "The backbone was pretrained on ImageNet (1.2M images, 1000 classes). "
         "It extracts edges, textures, shapes, and higher-level visual patterns."),
        ("5", "Classification Head",
         "The final fully-connected layer produces 2 raw scores (logits).",
         "One score for REAL (class 0) and one for AI-GENERATED (class 1). "
         "This layer was trained from scratch on CIFAKE."),
        ("6", "Softmax",
         "Softmax converts the two logits into estimated probabilities.",
         "The probabilities sum to 1.0. They represent the model's confidence "
         "in each class — not a guarantee of correctness."),
        ("7", "Prediction",
         "The class with the higher probability becomes the predicted label.",
         "The result, confidence score, and both probabilities are returned "
         "to the user interface."),
    ]

    for num, title, desc, detail in steps:
        st.markdown(
            f"""
            <div class="pipeline-step">
              <div class="step-num">{num}</div>
              <div>
                <div class="step-text"><b>{title}</b> — {desc}</div>
                <div class="step-detail">{detail}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title" style="font-size:1.2rem;">'
        'Model Architecture</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("""
        <div class="card">
          <div class="sub-heading">ResNet-18 Backbone</div>
          <div class="step-detail">
            18-layer residual network pretrained on ImageNet.<br>
            Residual connections prevent vanishing gradients.<br>
            Output: 512-dimensional feature vector.<br>
            Frozen during initial training; optionally unfrozen for fine-tuning.
          </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
          <div class="sub-heading">Classification Head</div>
          <div class="step-detail">
            Linear(512 → 2) replaces the original Linear(512 → 1000).<br>
            Trained with CrossEntropyLoss and AdamW optimiser.<br>
            LR scheduler: StepLR (step=7, γ=0.1).<br>
            Best checkpoint selected by validation F1.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
      <div class="sub-heading">Transfer Learning Strategy</div>
      <div class="step-detail">
        <b>Phase 1 — Frozen backbone:</b> Only the 2-class linear head is trained.
        This is fast and prevents the pretrained features from being overwritten early.<br><br>
        <b>Phase 2 — Fine-tuning (optional):</b> All layers are unfrozen and trained
        with a reduced learning rate (lr × 0.1). This allows the backbone to adapt
        specifically to the real-vs-AI-generated distinction.
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[3]:
    st.markdown('<div class="section-title">Model & Results</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">'
        'Official CIFAKE held-out test results. '
        'Computed once on the 20,000-image test set after training was complete. '
        'The test set was never used during training or validation.'
        '</div>',
        unsafe_allow_html=True,
    )

    metrics = load_metrics()
    if not metrics:
        st.error("results/metrics/test_metrics.json not found. "
                 "Run src/evaluate.py first.")
        st.stop()

    acc   = metrics["test_accuracy"]  * 100
    prec  = metrics["test_precision"] * 100
    rec   = metrics["test_recall"]    * 100
    f1    = metrics["test_f1"]        * 100
    auc   = metrics["test_roc_auc"]   * 100
    epoch = metrics.get("checkpoint_epoch", "—")
    cm    = metrics.get("confusion_matrix", {})
    per   = metrics.get("per_class", {})

    st.markdown("""
    <div class="card-accent">
      <div class="banner-label">Official CIFAKE Held-Out Test Results</div>
      <div class="banner-sub">
        Test set: 20,000 images (10,000 REAL + 10,000 AI-GENERATED) ·
        Never seen during training or validation · Seed: 42
      </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in [
        (c1, "Accuracy",  f"{acc:.2f}%"),
        (c2, "Precision", f"{prec:.2f}%"),
        (c3, "Recall",    f"{rec:.2f}%"),
        (c4, "F1-Score",  f"{f1:.2f}%"),
        (c5, "ROC-AUC",   f"{auc:.2f}%"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{val}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sub-heading">Per-Class Metrics</div>',
                unsafe_allow_html=True)

    col_r, col_a = st.columns(2, gap="large")
    for col, cls_name in [(col_r, "REAL"), (col_a, "AI-GENERATED")]:
        with col:
            d = per.get(cls_name, {})
            st.markdown(
                f'<div class="card"><div class="sub-heading">{cls_name}</div>',
                unsafe_allow_html=True,
            )
            _prob_bar("Precision", d.get("precision", 0), "var(--accent)")
            _prob_bar("Recall",    d.get("recall",    0), "var(--accent)")
            _prob_bar("F1",        d.get("f1",        0), "var(--accent)")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sub-heading">Confusion Matrix Values</div>',
                unsafe_allow_html=True)

    tn = cm.get("TN", 0); fp = cm.get("FP", 0)
    fn = cm.get("FN", 0); tp = cm.get("TP", 0)

    st.markdown(
        f"""
        <div class="card">
          <div class="cm-grid">
            <div class="cm-cell cm-cell-good">
              <div class="cm-cell-label">True Negative (TN)</div>
              <div class="cm-cell-value-good">{tn:,}</div>
              <div class="cm-cell-sub">REAL → REAL</div>
            </div>
            <div class="cm-cell cm-cell-bad">
              <div class="cm-cell-label">False Positive (FP)</div>
              <div class="cm-cell-value-bad">{fp:,}</div>
              <div class="cm-cell-sub">REAL → AI-GEN</div>
            </div>
            <div class="cm-cell cm-cell-bad">
              <div class="cm-cell-label">False Negative (FN)</div>
              <div class="cm-cell-value-bad">{fn:,}</div>
              <div class="cm-cell-sub">AI-GEN → REAL</div>
            </div>
            <div class="cm-cell cm-cell-good">
              <div class="cm-cell-label">True Positive (TP)</div>
              <div class="cm-cell-value-good">{tp:,}</div>
              <div class="cm-cell-sub">AI-GEN → AI-GEN</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col_cm, col_roc = st.columns(2, gap="large")
    with col_cm:
        st.markdown('<div class="sub-heading">Confusion Matrix</div>',
                    unsafe_allow_html=True)
        if CM_PATH.exists():
            st.image(str(CM_PATH), use_container_width=True)
        else:
            st.info("confusion_matrix.png not found. Run src/evaluate.py.")
    with col_roc:
        st.markdown('<div class="sub-heading">ROC Curve</div>',
                    unsafe_allow_html=True)
        if ROC_PATH.exists():
            st.image(str(ROC_PATH), use_container_width=True)
        else:
            st.info("roc_curve.png not found. Run src/evaluate.py.")

    st.markdown("<br>", unsafe_allow_html=True)

    with st.expander("Training Configuration"):
        st.markdown(
            f"""
            <div class="mono-block">
            Architecture &nbsp;&nbsp;&nbsp;: {CFG['model']['name']}<br>
            Pretrained &nbsp;&nbsp;&nbsp;&nbsp;: ImageNet (IMAGENET1K_V1)<br>
            Num classes &nbsp;&nbsp;&nbsp;: {CFG['model']['num_classes']}<br>
            Freeze backbone : {CFG['model']['freeze_backbone']}<br>
            Unfreeze epoch &nbsp;: {CFG['model']['unfreeze_after_epoch']}<br>
            <br>
            Batch size &nbsp;&nbsp;&nbsp;&nbsp;: {CFG['training']['batch_size']}<br>
            Epochs &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {CFG['training']['epochs']}<br>
            Optimizer &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {CFG['training']['optimizer'].upper()}<br>
            Learning rate &nbsp;: {CFG['training']['learning_rate']}<br>
            Weight decay &nbsp;&nbsp;: {CFG['training']['weight_decay']}<br>
            Scheduler &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {CFG['training']['scheduler']}<br>
            Early stopping &nbsp;: patience={CFG['training']['early_stopping_patience']}<br>
            Best metric &nbsp;&nbsp;&nbsp;: {CFG['training']['save_best_metric']}<br>
            <br>
            Best checkpoint epoch : {epoch}<br>
            Seed &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {CFG['project']['seed']}<br>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "These results were produced by running `src/evaluate.py` on the "
        "held-out CIFAKE test set after training. They do not represent "
        "performance on all AI generators or real-world image distributions."
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT / LIMITATIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[4]:
    st.markdown('<div class="section-title">About & Limitations</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">'
        'Research context, known limitations, and academic integrity.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    <div class="card-accent">
      <div class="sub-heading">Project Overview</div>
      <div class="step-detail">
        This project develops and evaluates a deep-learning binary image classifier
        that distinguishes between <b>REAL</b> photographs and <b>AI-GENERATED</b>
        images. The classifier uses transfer learning with a pretrained ResNet-18
        backbone and a new binary classification head trained on the CIFAKE dataset.
        <br><br>
        The research investigates standard binary classification (REAL vs AI-GENERATED)
        and evaluates how well the trained model generalises to images from generators
        not represented in the training data.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sub-heading" style="font-size:1.05rem;">'
                'Known Limitations</div>', unsafe_allow_html=True)

    limitations = [
        ("🎯", "Training Distribution",
         "The model was trained primarily on CIFAKE, which contains images from a "
         "specific set of AI generators. Performance on images from generators not "
         "represented in the training data may be significantly lower."),
        ("📊", "Confidence ≠ Truth",
         "Model confidence (Softmax probability) is an estimate of the model's "
         "certainty given its training distribution — not a guarantee of correctness. "
         "A high confidence score does not prove an image is real or AI-generated."),
        ("🖼️", "Image Quality Effects",
         "JPEG compression, resizing, brightness changes, and other image processing "
         "operations can affect prediction confidence."),
        ("📐", "Resolution Mismatch",
         "CIFAKE images are 32×32 pixels. Real-world images are typically much larger. "
         "All images are resized to 224×224 for inference, which may discard "
         "fine-grained details present in high-resolution images."),
        ("🔄", "Evolving Generators",
         "AI image generation technology improves rapidly. A model trained today may "
         "not detect images from newer generators released after training."),
        ("⚖️", "Not a Forensic Tool",
         "This is a research prototype, not a production forensic tool. It should not "
         "be used as the sole basis for any decision about image authenticity."),
        ("🌍", "Real-World Generalisation",
         "Generalisation to real-world image distributions requires additional "
         "evaluation beyond the CIFAKE benchmark. External evaluation results are "
         "qualitative demonstrations, not statistically valid benchmarks."),
    ]

    for icon, title, desc in limitations:
        st.markdown(
            f"""
            <div class="pipeline-step">
              <div class="step-num">{icon}</div>
              <div>
                <div class="step-text"><b>{title}</b></div>
                <div class="step-detail">{desc}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
      <div class="sub-heading">Research Integrity</div>
      <div class="step-detail">
        All experimental results in this project were produced by running the code
        on the hardware listed below. No results were fabricated or copied from
        published papers. Published research was used only as conceptual background.
        <br><br>
        The official CIFAKE baseline results (Accuracy 81.75%, F1 82.18%,
        ROC-AUC 89.96%) are clearly separated from any external or qualitative
        demonstrations. External image predictions are labelled as demonstrations
        and are not presented as statistically valid benchmarks.
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sub-heading">Hardware Used</div>',
                unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="card">
          <div class="mono-block">
          GPU &nbsp;&nbsp;&nbsp;&nbsp;: NVIDIA GeForce GTX 1650 (4 GB VRAM)<br>
          CUDA &nbsp;&nbsp;&nbsp;: 12.1<br>
          Python &nbsp;: 3.11<br>
          PyTorch : 2.5.1+cu121<br>
          OS &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: Windows 11<br>
          Device &nbsp;: {DEVICE}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    with st.expander("Future Work"):
        st.markdown("""
        <div class="step-detail" style="line-height:1.9;">
        • Evaluate additional pretrained backbones (EfficientNet, ViT) for comparison.<br>
        • Implement Grad-CAM visualisation to highlight regions influencing predictions.<br>
        • Collect images from newer generators (DALL-E 3, Midjourney v6) for robustness testing.<br>
        • Investigate frequency-domain features as complementary inputs.<br>
        • Create a robust training configuration with JPEG compression and blur augmentation.<br>
        • Deploy as a REST API using FastAPI for integration with other tools.<br>
        • Evaluate cross-generator generalisation with per-generator labels.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
      AI-Generated Image Detector &nbsp;·&nbsp; ResNet-18 Transfer Learning
      &nbsp;·&nbsp; CIFAKE Dataset &nbsp;·&nbsp; Research Prototype<br>
      All results are from actual experiments. No results were fabricated.
    </div>
    """, unsafe_allow_html=True)
