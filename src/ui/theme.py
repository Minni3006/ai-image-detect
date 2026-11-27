"""
theme.py
Design tokens and global CSS for the dashboard.

How the theme works:
  The app owns the theme (session_state["dark_mode"]), not Streamlit's
  settings menu. On every run we inject ONE stylesheet whose :root tokens
  match the selected theme. All custom HTML components and all native
  Streamlit widgets used by the app are styled through these tokens only,
  so nothing keeps a colour from the other theme.

  (The previous implementation used [data-theme="dark"] selectors, but
  Streamlit never sets that attribute, so dark mode never applied.)
"""

LIGHT = {
    "bg": "#f5f7fb",
    "surface": "#ffffff",
    "surface-2": "#f1f4f9",
    "border": "#e3e8ef",
    "border-strong": "#cbd5e1",
    "text": "#0f172a",
    "text-2": "#334155",
    "muted": "#64748b",
    "accent": "#4f46e5",
    "accent-hover": "#4338ca",
    "accent-soft": "#eef2ff",
    "accent-contrast": "#ffffff",
    "real": "#047857",
    "real-soft": "#ecfdf5",
    "real-border": "#a7f3d0",
    "ai": "#6d28d9",
    "ai-soft": "#f5f3ff",
    "ai-border": "#ddd6fe",
    "warn": "#92400e",
    "warn-soft": "#fffbeb",
    "warn-border": "#fcd34d",
    "danger": "#b91c1c",
    "danger-soft": "#fef2f2",
    "danger-border": "#fca5a5",
    "info": "#1d4ed8",
    "info-soft": "#eff6ff",
    "info-border": "#bfdbfe",
    "ok": "#16a34a",
    "track": "#e8edf4",
    "sidebar": "#ffffff",
    "code": "#f1f5f9",
    "shadow": "0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.06)",
    "figure-bg": "#ffffff",
}

DARK = {
    "bg": "#0b1220",
    "surface": "#111a2e",
    "surface-2": "#16213a",
    "border": "#22304a",
    "border-strong": "#33445f",
    "text": "#e6ebf5",
    "text-2": "#c3cddd",
    "muted": "#8d9bb4",
    "accent": "#818cf8",
    "accent-hover": "#a5b4fc",
    "accent-soft": "#252e66",
    "accent-contrast": "#0b1220",
    "real": "#34d399",
    "real-soft": "#0c2a22",
    "real-border": "#14532d",
    "ai": "#b4a0fb",
    "ai-soft": "#211a3d",
    "ai-border": "#4c3a8a",
    "warn": "#fbbf24",
    "warn-soft": "#2a2111",
    "warn-border": "#6b5216",
    "danger": "#f87171",
    "danger-soft": "#2d1517",
    "danger-border": "#7f1d1d",
    "info": "#93c5fd",
    "info-soft": "#132042",
    "info-border": "#1e3a8a",
    "ok": "#4ade80",
    "track": "#22304a",
    "sidebar": "#0e1628",
    "code": "#0b1322",
    "shadow": "0 1px 2px rgba(0,0,0,.3), 0 6px 18px rgba(0,0,0,.28)",
    "figure-bg": "#ffffff",
}


def tokens(dark: bool) -> dict:
    return DARK if dark else LIGHT


_CSS = """
:root { __TOKENS__ color-scheme: __SCHEME__; }

/* ── Base ─────────────────────────────────────────────────────────── */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg) !important;
  color: var(--text) !important;
}
.stApp, .stApp button, .stApp input, .stApp textarea {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
[data-testid="stHeader"] { background: var(--bg) !important; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container {
  padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 { color: var(--text) !important; }
.stApp p, .stApp li { color: var(--text-2); }
.stApp [data-testid="stMarkdownContainer"] { color: var(--text-2); }
.stApp a { color: var(--accent); }
.stApp code { background: var(--code) !important; color: var(--text) !important; border-radius: 6px; }
.stApp hr { border-color: var(--border) !important; }
[data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; }

/* ── Sidebar ──────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--sidebar) !important;
  border-right: 1px solid var(--border) !important;
}
/* Material icons carry an inline light-theme colour; re-tint them for both themes. */
.stApp span[data-testid="stIconMaterial"][color] { color: var(--muted) !important; }
.stApp [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] span[data-testid="stIconMaterial"][color] { color: var(--accent-contrast) !important; }
.stApp [data-testid="stIconMaterial"], [data-testid="stSidebarCollapseButton"] span,
[data-testid="stExpandSidebarButton"] span { color: var(--muted) !important; }
[data-testid="stExpandSidebarButton"] { background: var(--surface) !important; }

/* ── Buttons (Streamlit 1.62 DOM: div[data-testid=stButton] > button[data-testid=stBaseButton-*]) ── */
.stApp button[data-testid="stBaseButton-secondary"] {
  background: var(--surface) !important; color: var(--text) !important;
  border: 1px solid var(--border-strong) !important; border-radius: 10px;
  font-weight: 600; transition: background .15s, border-color .15s, color .15s;
}
.stApp button[data-testid="stBaseButton-secondary"]:hover {
  border-color: var(--accent) !important; color: var(--accent) !important;
}
.stApp button[data-testid="stBaseButton-primary"] {
  background: var(--accent) !important; color: var(--accent-contrast) !important;
  border: 1px solid var(--accent) !important; border-radius: 10px; font-weight: 700;
}
.stApp button[data-testid="stBaseButton-primary"]:hover {
  background: var(--accent-hover) !important; border-color: var(--accent-hover) !important;
}
/* Button labels are markdown inside the button: always inherit the button colour. */
.stApp button[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"],
.stApp button[data-testid^="stBaseButton"] p,
.stApp button[data-testid^="stBaseButton"] span { color: inherit !important; }
.stApp button[data-testid^="stBaseButton"]:disabled { opacity: .5; }
.st-key-bigbtn button { padding: .85rem 1rem !important; letter-spacing: .05em; }
.st-key-bigbtn button p { font-size: 1.02rem !important; font-weight: 800; }

/* Sidebar navigation items */
[data-testid="stSidebar"] [data-testid="stButton"] { margin-bottom: -.55rem; }
[data-testid="stSidebar"] button[data-testid^="stBaseButton-"]:not([data-testid$="headerNoPadding"]) {
  justify-content: flex-start; text-align: left; box-shadow: none !important;
  border: 1px solid transparent !important; background: transparent !important;
  color: var(--text-2) !important; padding: .55rem .8rem; border-radius: 10px;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background: var(--surface-2) !important; color: var(--text) !important;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background: var(--accent-soft) !important; color: var(--accent) !important;
}
[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] > div,
[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] > div > span { justify-content: flex-start !important; width: 100%; }
[data-testid="stSidebar"] button p { font-size: .93rem; font-weight: 500; text-align: left; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p { font-weight: 700; }

/* ── Toggle / checkbox / labels ───────────────────────────────────── */
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p,
.stApp label, .stApp label p, .stApp [data-testid="stCheckbox"] p { color: var(--text-2) !important; }

/* ── File uploader ────────────────────────────────────────────────── */
[data-testid="stFileUploader"] > label { display: none; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important;
  border: 2px dashed var(--border-strong) !important;
  border-radius: 16px !important; padding: 2.2rem 1.4rem !important;
  transition: border-color .15s, background .15s;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important; background: var(--accent-soft) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small {
  color: var(--muted) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] svg { color: var(--accent) !important; fill: var(--accent) !important; }
.stApp [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {
  background: var(--accent) !important; color: var(--accent-contrast) !important; border: 1px solid var(--accent) !important;
}
[data-testid="stFileUploaderFile"], .stApp [data-testid="stFileChip"] { background: var(--surface-2) !important; border: 1px solid var(--border) !important;
  border-radius: 10px; }
[data-testid="stFileChip"] *, [data-testid="stFileUploaderFile"] * { color: var(--text-2) !important; background-color: transparent !important; }
[data-testid="stFileUploaderDeleteBtn"] button { background: transparent !important; border: none !important; }
[data-testid="stFileUploaderDeleteBtn"] svg { color: var(--muted) !important; }

/* ── Expander & status ────────────────────────────────────────────── */
.stApp [data-testid="stExpander"] details {
  background: var(--surface) !important; border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary * { color: var(--text) !important; }
.stApp [data-testid="stExpander"] summary:hover { background: var(--surface-2) !important; }
.stApp [data-testid="stExpander"] svg { color: var(--muted); }
.stApp [data-testid="stExpanderIconCheck"] { color: var(--ok) !important; }
.stApp [data-testid="stExpanderDetails"] { color: var(--text-2); }

/* ── Tabs ─────────────────────────────────────────────────────────── */
.stApp [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--border); }
.stApp [data-baseweb="tab"] { background: transparent !important; }
.stApp [data-baseweb="tab"] p { color: var(--muted) !important; font-weight: 600; }
.stApp [data-baseweb="tab"][aria-selected="true"] p { color: var(--accent) !important; }
.stApp [data-baseweb="tab-highlight"] { background: var(--accent) !important; }
.stApp [data-baseweb="tab-border"] { background: var(--border) !important; }

/* ── Images ───────────────────────────────────────────────────────── */
.stApp [data-testid="stImage"] img { border-radius: 12px; }
.stApp [data-testid="stImageCaption"], .stApp [data-testid="stImage"] div { color: var(--muted) !important; }
[class*="st-key-figure"] [data-testid="stImage"] img { background: var(--figure-bg); padding: 6px; border: 1px solid var(--border); }

.st-key-preview img, .st-key-preview_small img { max-height: 380px; object-fit: contain;
  background: var(--surface-2); border: 1px solid var(--border); }
.st-key-preview_small img { image-rendering: pixelated; }

/* ── Custom components ────────────────────────────────────────────── */
.brand { display:flex; align-items:center; gap:.7rem; padding:.2rem .2rem 1rem .2rem;
  border-bottom:1px solid var(--border); margin-bottom: .9rem; }
.brand-logo { width:40px; height:40px; border-radius:11px; display:flex; align-items:center;
  justify-content:center; background: var(--accent); color: var(--accent-contrast) !important; flex-shrink:0; }
.brand-logo svg { stroke: var(--accent-contrast) !important; }
.brand-name { font-weight:800; font-size:1.02rem; color: var(--text) !important; line-height:1.15; }
.brand-sub { font-size:.74rem; color: var(--muted) !important; }
.nav-caption { font-size:.7rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  color: var(--muted) !important; margin: .2rem .3rem .5rem .3rem; }

.sys-card { margin-top: 1.4rem; padding: .9rem 1rem; border-radius: 12px;
  background: var(--surface-2); border: 1px solid var(--border); font-size: .82rem; }
.sys-title { font-size:.7rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  color: var(--muted) !important; margin-bottom:.5rem; }
.sys-row { display:flex; align-items:center; gap:.45rem; color: var(--text) !important; font-weight:600; margin-bottom:.25rem; }
.sys-detail { color: var(--muted) !important; font-size:.76rem; margin-left: 1.05rem; }
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; flex-shrink:0; }
.dot-ok { background: var(--ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--ok) 22%, transparent); }
.dot-bad { background: var(--danger); }
.dot-cpu { background: var(--warn); }

.app-header { padding-bottom: .2rem; }
.app-title { font-size: 1.85rem; font-weight: 800; color: var(--text); letter-spacing: -.02em; line-height:1.15; }
.app-subtitle { font-size: .98rem; color: var(--muted); margin-top: .25rem; }
.status-pill { display:inline-flex; align-items:center; gap:.45rem; padding:.38rem .8rem; border-radius:999px;
  background: var(--surface); border:1px solid var(--border); font-size:.8rem; font-weight:600; color: var(--text-2);
  box-shadow: var(--shadow); white-space: nowrap; }
.header-rule { border:none; border-top:1px solid var(--border); margin: .9rem 0 1.6rem 0; }

.page-eyebrow { font-size:.74rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color: var(--accent); }
.page-title { font-size: 1.5rem; font-weight: 800; color: var(--text); letter-spacing:-.015em; margin:.15rem 0 .25rem 0; }
.page-sub { font-size: .95rem; color: var(--muted); margin-bottom: 1.3rem; line-height:1.55; }
.section-title { font-size: 1.06rem; font-weight: 700; color: var(--text); margin: 1.6rem 0 .8rem 0; }

.card { background: var(--surface); border:1px solid var(--border); border-radius:16px;
  padding: 1.3rem 1.4rem; box-shadow: var(--shadow); margin-bottom: 1rem; color: var(--text-2); }
.card h4 { margin: 0 0 .5rem 0; font-size: 1rem; font-weight: 700; color: var(--text); padding:0; }
.card p { margin: 0; line-height: 1.6; font-size: .92rem; color: var(--text-2); }
.card-muted { background: var(--surface-2); box-shadow: none; }

.hero { background: var(--surface); border:1px solid var(--border); border-radius: 20px; padding: 2rem 2.1rem;
  box-shadow: var(--shadow); margin-bottom: 1.3rem; position: relative; overflow: hidden; }
.hero::after { content:""; position:absolute; right:-80px; top:-80px; width:260px; height:260px; border-radius:50%;
  background: var(--accent-soft); opacity:.9; }
.hero > * { position: relative; z-index: 1; }
.hero-title { font-size: 1.7rem; font-weight: 800; color: var(--text); letter-spacing:-.02em; margin: .35rem 0 .5rem 0; }
.hero-text { font-size: 1rem; color: var(--text-2); max-width: 640px; line-height: 1.65; }
.hero-chips { display:flex; flex-wrap:wrap; gap:.5rem; margin-top: 1.1rem; }
.chip { display:inline-flex; align-items:center; gap:.35rem; padding:.3rem .7rem; border-radius:999px; font-size:.78rem;
  font-weight:600; background: var(--surface-2); border:1px solid var(--border); color: var(--text-2); }

.stat-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-bottom: .6rem; }
.stat { background: var(--surface); border:1px solid var(--border); border-radius:16px; padding: 1.15rem 1.25rem;
  box-shadow: var(--shadow); display:flex; gap: .95rem; align-items:flex-start; }
.stat-icon { width:42px; height:42px; border-radius:12px; background: var(--accent-soft); color: var(--accent);
  display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.stat-icon svg { stroke: var(--accent); }
.stat-label { font-size:.76rem; font-weight:600; color: var(--muted); text-transform: uppercase; letter-spacing:.06em; }
.stat-value { font-size:1.55rem; font-weight:800; color: var(--text); letter-spacing:-.02em; line-height:1.2; margin-top:.15rem; }
.stat-sub { font-size:.78rem; color: var(--muted); margin-top:.15rem; }

.callout { display:flex; gap:.8rem; align-items:flex-start; border-radius:12px; padding: .85rem 1rem;
  border:1px solid; margin: .4rem 0 1rem 0; font-size:.9rem; line-height:1.55; }
.callout svg { flex-shrink:0; margin-top:.1rem; }
.callout-title { font-weight:700; margin-bottom:.1rem; }
.callout-body { color: var(--text-2); }
.callout-info    { background: var(--info-soft);    border-color: var(--info-border); }
.callout-info .callout-title, .callout-info svg { color: var(--info); stroke: var(--info); }
.callout-warn    { background: var(--warn-soft);    border-color: var(--warn-border); }
.callout-warn .callout-title, .callout-warn svg { color: var(--warn); stroke: var(--warn); }
.callout-danger  { background: var(--danger-soft);  border-color: var(--danger-border); }
.callout-danger .callout-title, .callout-danger svg { color: var(--danger); stroke: var(--danger); }
.callout-neutral { background: var(--surface-2);    border-color: var(--border); }
.callout-neutral .callout-title, .callout-neutral svg { color: var(--text); stroke: var(--muted); }

.kv { display:grid; grid-template-columns: minmax(110px, auto) 1fr; gap: .5rem 1rem; font-size: .9rem; }
.kv .k { color: var(--muted); }
.kv .v { color: var(--text); font-weight: 600; word-break: break-word; }

.panel-title { font-size:.74rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color: var(--muted); margin-bottom:.7rem; }
.ready { text-align:center; padding: 2.2rem 1rem 1.4rem 1rem; }
.ready-icon { width:58px; height:58px; margin: 0 auto .8rem auto; border-radius:16px; background: var(--accent-soft);
  display:flex; align-items:center; justify-content:center; }
.ready-icon svg { stroke: var(--accent); }
.ready-title { font-size:1.15rem; font-weight:700; color: var(--text); }
.ready-text { font-size:.88rem; color: var(--muted); margin-top:.3rem; }

.result { border-radius: 18px; padding: 1.5rem 1.5rem 1.3rem 1.5rem; border: 1px solid; margin-bottom: 1rem; }
.result-real { background: var(--real-soft); border-color: var(--real-border); }
.result-ai   { background: var(--ai-soft);   border-color: var(--ai-border); }
.result-eyebrow { font-size:.72rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase; color: var(--muted); }
.result-class { font-size: 2.1rem; font-weight: 800; letter-spacing: -.01em; margin: .2rem 0 .1rem 0; line-height:1.15; }
.result-real .result-class { color: var(--real); }
.result-ai .result-class { color: var(--ai); }
.result-conf { font-size: .98rem; color: var(--text-2); }
.result-conf b { color: var(--text); font-size: 1.15rem; }
.result-explain { font-size: .9rem; color: var(--text-2); margin-top: .8rem; line-height:1.55;
  border-top: 1px solid var(--border); padding-top: .8rem; }
.badge { display:inline-block; font-size:.72rem; font-weight:700; padding:.18rem .55rem; border-radius:999px;
  margin-left:.4rem; vertical-align: middle; background: var(--warn-soft); color: var(--warn); border:1px solid var(--warn-border); }

.prob { margin-bottom: .95rem; }
.prob-head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:.35rem; }
.prob-name { font-size:.86rem; font-weight:600; color: var(--muted); }
.prob-val { font-size:.95rem; font-weight:600; color: var(--muted); font-variant-numeric: tabular-nums; }
.prob.lead .prob-name, .prob.lead .prob-val { color: var(--text); font-weight:800; }
.prob.lead .prob-val { font-size: 1.15rem; }
.track { height: 12px; border-radius:999px; background: var(--track); overflow:hidden; }
.fill { height:100%; border-radius:999px; }
.fill-real { background: var(--real); }
.fill-ai { background: var(--ai); }
.prob:not(.lead) .fill { opacity: .45; }

.split { display:flex; height: 34px; border-radius: 10px; overflow:hidden; border:1px solid var(--border); }
.split > div { display:flex; align-items:center; justify-content:center; font-size:.78rem; font-weight:700;
  color: var(--accent-contrast); white-space:nowrap; overflow:hidden; }
.split .s-real { background: var(--real); }
.split .s-ai { background: var(--ai); }
.split-legend { display:flex; justify-content:space-between; font-size:.8rem; color: var(--muted); margin-top:.4rem; }

.donut-wrap { display:flex; align-items:center; gap: 1.4rem; flex-wrap: wrap; }
.donut { width: 132px; height: 132px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.donut-inner { width: 98px; height: 98px; border-radius:50%; background: var(--surface); display:flex; flex-direction:column;
  align-items:center; justify-content:center; }
.donut-val { font-size: 1.25rem; font-weight: 800; color: var(--text); }
.donut-lbl { font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }

.pipeline { display:flex; flex-wrap:wrap; align-items:stretch; gap:.5rem; }
.pipe-step { flex: 1 1 140px; background: var(--surface); border:1px solid var(--border); border-radius:14px;
  padding: .95rem .9rem; box-shadow: var(--shadow); min-width: 130px; }
.pipe-num { width:26px; height:26px; border-radius:8px; background: var(--accent-soft); color: var(--accent);
  font-size:.8rem; font-weight:800; display:flex; align-items:center; justify-content:center; margin-bottom:.55rem; }
.pipe-title { font-size:.8rem; font-weight:800; letter-spacing:.04em; text-transform:uppercase; color: var(--text); }
.pipe-text { font-size:.8rem; color: var(--muted); margin-top:.25rem; line-height:1.45; }
.pipe-arrow { display:flex; align-items:center; color: var(--muted); font-size: 1.1rem; }
.pipeline.vertical { flex-direction: column; align-items: center; }
.pipeline.vertical .pipe-step { width: 100%; max-width: 560px; flex: none; display:flex; gap: .9rem; align-items:flex-start; }
.pipeline.vertical .pipe-num { margin-bottom: 0; flex-shrink: 0; }
.pipeline.vertical .pipe-arrow { height: 22px; }
@media (max-width: 900px) { .pipeline:not(.vertical) .pipe-arrow { display:none; } }

.metric-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin-bottom: 1rem; }
.metric { background: var(--surface); border:1px solid var(--border); border-radius:16px; padding: 1.1rem 1.2rem; box-shadow: var(--shadow); }
.metric-name { font-size:.76rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color: var(--muted); }
.metric-value { font-size: 1.9rem; font-weight: 800; color: var(--text); letter-spacing:-.02em; margin:.2rem 0 .1rem 0;
  font-variant-numeric: tabular-nums; }
.metric-desc { font-size:.8rem; color: var(--muted); line-height:1.45; }
.metric-bar { height:6px; border-radius:999px; background: var(--track); margin-top:.7rem; overflow:hidden; }
.metric-bar > div { height:100%; background: var(--accent); border-radius:999px; }

.cm { display:grid; grid-template-columns: auto 1fr 1fr; gap: .5rem; font-size:.86rem; }
.cm .h { color: var(--muted); font-weight:600; font-size:.76rem; text-transform:uppercase; letter-spacing:.05em;
  display:flex; align-items:center; justify-content:center; text-align:center; padding:.3rem; }
.cm .cell { border-radius: 12px; padding: .9rem .6rem; text-align:center; border:1px solid var(--border); }
.cm .cell b { display:block; font-size: 1.35rem; color: var(--text); font-variant-numeric: tabular-nums; }
.cm .cell span { color: var(--muted); font-size:.75rem; }
.cm .good { background: var(--real-soft); border-color: var(--real-border); }
.cm .bad { background: var(--danger-soft); border-color: var(--danger-border); }

.table-wrap { overflow-x:auto; border:1px solid var(--border); border-radius: 14px; background: var(--surface); box-shadow: var(--shadow); }
table.data { width:100%; border-collapse: collapse; font-size: .88rem; }
table.data th { text-align:left; padding:.75rem 1rem; background: var(--surface-2); color: var(--muted) !important;
  font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; border-bottom:1px solid var(--border); white-space:nowrap; }
table.data td { padding:.7rem 1rem; color: var(--text-2); border-bottom:1px solid var(--border); white-space:nowrap; }
table.data tr:last-child td { border-bottom: none; }
table.data td.num { font-variant-numeric: tabular-nums; text-align:right; }
table.data th.num { text-align:right; }
.tag { display:inline-block; padding:.15rem .55rem; border-radius:999px; font-size:.74rem; font-weight:700; border:1px solid; }
.tag-real { color: var(--real); background: var(--real-soft); border-color: var(--real-border); }
.tag-ai { color: var(--ai); background: var(--ai-soft); border-color: var(--ai-border); }

.steps { counter-reset: s; margin: 0; padding: 0; list-style: none; }
.steps li { position: relative; padding: .1rem 0 .85rem 2.4rem; color: var(--text-2); font-size:.9rem; line-height:1.5; }
.steps li::before { counter-increment: s; content: counter(s); position:absolute; left:0; top:0; width:26px; height:26px;
  border-radius:8px; background: var(--accent-soft); color: var(--accent); font-weight:800; font-size:.78rem;
  display:flex; align-items:center; justify-content:center; }
.steps li b { color: var(--text); }

.list-clean { margin:0; padding-left: 1.1rem; }
.list-clean li { margin-bottom: .45rem; font-size: .9rem; line-height: 1.55; color: var(--text-2); }
.list-clean li b { color: var(--text); }
.mono { font-family: 'Cascadia Code', Consolas, 'Fira Mono', monospace; font-size: .84rem; background: var(--code);
  color: var(--text-2); border-radius: 10px; padding: .9rem 1rem; border:1px solid var(--border); line-height:1.75; white-space: pre-wrap; }
.footer { margin-top: 2.6rem; padding-top: 1.1rem; border-top: 1px solid var(--border); text-align:center;
  font-size:.78rem; color: var(--muted); line-height:1.7; }
.empty { text-align:center; padding: 2.6rem 1rem; color: var(--muted); }
.empty-title { font-weight:700; color: var(--text); font-size: 1.02rem; margin-bottom: .25rem; }

/* Forensic & Batch additions */
.badge-pill { display:inline-flex; align-items:center; padding: .2rem .65rem; border-radius: 999px; font-size: .75rem; font-weight: 700; }
.badge-accent { background: var(--accent-soft); color: var(--accent); }
.badge-ok { background: var(--real-soft); color: var(--real); }
.badge-warn { background: var(--warn-soft); color: var(--warn); }
.badge-danger { background: var(--danger-soft); color: var(--danger); }
.badge-neutral { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }

.metric-pill { display:inline-block; background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: .35rem .75rem; font-size: .84rem; margin: .2rem; }
.mp-lbl { color: var(--muted); font-size: .78rem; }
.mp-val { color: var(--text); }
.mp-sub { color: var(--muted); font-size: .74rem; }

.compare-card { border: 1px solid var(--border); border-radius: 12px; padding: 1rem; background: var(--surface); }
.diff-pill { font-weight: 800; font-size: .88rem; padding: .2rem .6rem; border-radius: 6px; }
"""


def build_css(dark: bool) -> str:
    t = tokens(dark)
    token_css = " ".join(f"--{k}: {v};" for k, v in t.items())
    css = _CSS.replace("__TOKENS__", token_css).replace("__SCHEME__", "dark" if dark else "light")
    return f"<style>{css}</style>"
