"""
components.py
Small, theme-safe HTML building blocks for the dashboard.

Every colour comes from the CSS tokens in theme.py, so components work in
both light and dark mode without per-theme code.
"""

import html as _html
from typing import Iterable, List, Optional, Sequence, Tuple

import streamlit as st

# Minimal stroke icons (24×24, currentColor) — used sparingly.
_ICON_PATHS = {
    "logo": '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><circle cx="12" cy="12" r="3"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "chart": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
                '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 002 2h12a2 2 0 002-2v-3"/>',
    "scan": '<path d="M3 7V5a2 2 0 012-2h2M17 3h2a2 2 0 012 2v2M21 17v2a2 2 0 01-2 2h-2M7 21H5a2 2 0 01-2-2v-2"/>'
            '<path d="M7 12h10"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17h.01"/>',
    "x": '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
    "file": '<path d="M13 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V9z"/><polyline points="13 2 13 9 20 9"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "download": '<path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>')


def esc(text) -> str:
    return _html.escape(str(text))


def html(markup: str) -> None:
    """
    Render raw HTML. Lines are stripped and blank lines removed so that
    Markdown never interprets indented HTML as a code block.
    """
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    html(f"""
    <div class="page-eyebrow">{esc(eyebrow)}</div>
    <div class="page-title">{esc(title)}</div>
    {f'<div class="page-sub">{subtitle}</div>' if subtitle else ''}
    """)


def section_title(text: str) -> None:
    html(f'<div class="section-title">{esc(text)}</div>')


def callout(kind: str, title: str, body: str) -> None:
    ic = {"info": "info", "warn": "alert", "danger": "x", "neutral": "info"}[kind]
    html(f"""
    <div class="callout callout-{kind}">{icon(ic)}
    <div><div class="callout-title">{esc(title)}</div><div class="callout-body">{body}</div></div>
    </div>""")


def stat_cards(cards: Sequence[Tuple[str, str, str, str]]) -> None:
    """cards: (icon_name, label, value, sub)"""
    items = "".join(
        f'<div class="stat"><div class="stat-icon">{icon(ic, 22)}</div><div>'
        f'<div class="stat-label">{esc(label)}</div><div class="stat-value">{esc(value)}</div>'
        f'<div class="stat-sub">{esc(sub)}</div></div></div>'
        for ic, label, value, sub in cards
    )
    html(f'<div class="stat-grid">{items}</div>')


def card(title: str, body: str, muted: bool = False) -> None:
    html(f'<div class="card{" card-muted" if muted else ""}"><h4>{esc(title)}</h4>{body}</div>')


def kv(rows: Iterable[Tuple[str, str]]) -> str:
    inner = "".join(f'<div class="k">{esc(k)}</div><div class="v">{v}</div>' for k, v in rows)
    return f'<div class="kv">{inner}</div>'


def pipeline(steps: Sequence[Tuple[str, str]], vertical: bool = False) -> None:
    arrow = "↓" if vertical else "→"
    parts: List[str] = []
    for i, (title, text) in enumerate(steps, 1):
        if i > 1:
            parts.append(f'<div class="pipe-arrow">{arrow}</div>')
        parts.append(
            f'<div class="pipe-step"><div class="pipe-num">{i}</div><div>'
            f'<div class="pipe-title">{esc(title)}</div><div class="pipe-text">{esc(text)}</div></div></div>'
        )
    html(f'<div class="pipeline{" vertical" if vertical else ""}">{"".join(parts)}</div>')


def prob_bars(prob_real: float, prob_ai: float) -> str:
    """Two probability bars; the higher one is emphasised."""
    lead_real = prob_real >= prob_ai
    rows = [("REAL", prob_real, "fill-real", lead_real),
            ("AI-GENERATED", prob_ai, "fill-ai", not lead_real)]
    out = ""
    for name, p, cls, lead in rows:
        out += (f'<div class="prob{" lead" if lead else ""}"><div class="prob-head">'
                f'<span class="prob-name">{name}</span><span class="prob-val">{p*100:.2f}%</span></div>'
                f'<div class="track"><div class="fill {cls}" style="width:{p*100:.2f}%"></div></div></div>')
    return out


def split_bar(prob_real: float, prob_ai: float) -> str:
    r, a = prob_real * 100, prob_ai * 100
    lbl_r = f"{r:.1f}%" if r >= 12 else ""
    lbl_a = f"{a:.1f}%" if a >= 12 else ""
    return (f'<div class="split"><div class="s-real" style="width:{r:.2f}%">{lbl_r}</div>'
            f'<div class="s-ai" style="width:{a:.2f}%">{lbl_a}</div></div>'
            f'<div class="split-legend"><span>■ REAL</span><span>AI-GENERATED ■</span></div>')


def donut(value: float, color_var: str, label: str) -> str:
    deg = value * 360
    return (f'<div class="donut" style="background: conic-gradient(var({color_var}) {deg:.1f}deg, var(--track) 0);">'
            f'<div class="donut-inner"><div class="donut-val">{value*100:.1f}%</div>'
            f'<div class="donut-lbl">{esc(label)}</div></div></div>')


def data_table(headers: Sequence[str], rows: Sequence[Sequence[str]], numeric: Optional[set] = None) -> None:
    numeric = numeric or set()
    th = "".join(f'<th class="{"num" if i in numeric else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    html(f'<div class="table-wrap"><table class="data"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>')


def class_tag(name: str) -> str:
    return f'<span class="tag {"tag-real" if name == "REAL" else "tag-ai"}">{esc(name)}</span>'


def badge(text: str, color_type: str = "accent") -> str:
    """Renders a neat pill badge: accent, ok, warn, danger, neutral."""
    return f'<span class="badge-pill badge-{color_type}">{esc(text)}</span>'


def metric_pill(label: str, value: str, sub: str = "") -> str:
    sub_span = f' <span class="mp-sub">({esc(sub)})</span>' if sub else ""
    return (f'<div class="metric-pill"><span class="mp-lbl">{esc(label)}:</span> '
            f'<strong class="mp-val">{esc(value)}</strong>'
            f'{sub_span}</div>')


def footer() -> None:
    html('<div class="footer">A Deep Learning Framework for Detecting AI-Generated Images · ResNet-18 · CIFAKE<br>'
         'Predictions are model confidence estimates, not definitive proof of image authenticity.</div>')
