"""
5_Annotated_Example.py — displays the expert-annotated Persona 14 vignette.

Annotations live in streamlit_app/annotated.py — edit the labels there and
reload this page. Sentences tagged with a node get a solid color; sentences
tagged with an edge get a two-color gradient.
"""

import html
import importlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_STREAMLIT_APP_DIR = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, _STREAMLIT_APP_DIR)

import annotated  # noqa: E402
importlib.reload(annotated)  # pick up edits without restarting Streamlit

from components.graph import render_cognitive_graph

_DATA_ROOT = Path(__file__).parents[4] / "data" / "vignettes"

st.set_page_config(page_title="Annotated Example", layout="wide")
st.title("Annotated Vignette Example — Persona 14")

VIGNETTE_SOURCES = {
    "gpt-5.4":          _DATA_ROOT / "full/gpt-5.4/experiment_14.json",
    "claude-haiku-4-5": _DATA_ROOT / "full/claude-haiku-4-5/experiment_14.json",
}

COMPONENT_COLORS = {
    "Triggers":   "#E0A100",
    "Memory":     "#3B7DD8",
    "Appraisals": "#9B59B6",
    "Strategies": "#2E9E55",
    "Threat":     "#E04A4A",
}

NODE_ORDER = ["Triggers", "Memory", "Negative Appraisals", "Threat", "Maladaptive Strategies"]


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def parse_label(label: str):
    label = (label or "").strip()
    if not label:
        return None
    sep = "->" if "->" in label else ("→" if "→" in label else None)
    if sep:
        src, tgt = [x.strip() for x in label.split(sep, 1)]
        return ("edge", src, tgt)
    return ("node", label, None)


def label_style(parsed):
    kind = parsed[0]
    if kind == "node":
        c = COMPONENT_COLORS.get(parsed[1], "#999999")
        return (f"background-color:{_hex_to_rgba(c, 0.34)};"
                f"border-bottom:2px solid {c};"), parsed[1]
    c1 = COMPONENT_COLORS.get(parsed[1], "#999999")
    c2 = COMPONENT_COLORS.get(parsed[2], "#999999")
    return (f"background:linear-gradient(120deg,"
            f"{_hex_to_rgba(c1, 0.42)},{_hex_to_rgba(c2, 0.42)});"
            f"border-bottom:2px solid {c2};"), f"{parsed[1]} → {parsed[2]}"


def find_span(text: str, snippet: str):
    words = snippet.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, text, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


@st.cache_data
def load_vignette(path_str: str) -> dict:
    with open(path_str, encoding="utf-8") as f:
        return json.load(f)


# ── Load data ─────────────────────────────────────────────────────────────────

source = getattr(annotated, "VIGNETTE_SOURCE", "gpt-5.4")
if source not in VIGNETTE_SOURCES:
    st.error(f"annotated.VIGNETTE_SOURCE = {source!r} is not a known source.")
    st.stop()

vig_path = VIGNETTE_SOURCES[source]
if not vig_path.exists():
    st.error(f"Vignette file not found: `{vig_path}`")
    st.stop()

data        = load_vignette(str(vig_path))
vignette    = data.get("vignette", "")
demo        = data.get("demographics", {}) or {}
self_report = data.get("self_report", {}) or {}
agg_edges   = data.get("agg_edges", {}) or {}
marks       = list(getattr(annotated, "MARKS", []))

# ── Locate spans ──────────────────────────────────────────────────────────────

spans, not_found = [], []
for snippet, label in marks:
    parsed = parse_label(label)
    if parsed is None:
        continue
    loc = find_span(vignette, snippet)
    if loc:
        spans.append((loc[0], loc[1], parsed))
    else:
        not_found.append(snippet)

spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
placed, cursor = [], -1
for start, end, parsed in spans:
    if start < cursor:
        continue
    placed.append((start, end, parsed))
    cursor = end

# ── Persona header ────────────────────────────────────────────────────────────

cols = st.columns(4)
cols[0].metric("Persona", "14")
cols[1].metric("Source", source)
cols[2].metric("Trauma type", demo.get("trauma_type", "?"))
cols[3].metric("PCL-5", demo.get("pcl5", "?"))

if not_found:
    with st.expander(f"{len(not_found)} snippet(s) not located"):
        for s in not_found:
            st.write(f"- {s}")

# ── Legend ────────────────────────────────────────────────────────────────────

chips = "".join(
    f'<span style="background-color:{_hex_to_rgba(c, 0.34)};'
    f'border-bottom:2px solid {c};padding:2px 8px;margin-right:8px;'
    f'border-radius:3px;">{name}</span>'
    for name, c in COMPONENT_COLORS.items()
)
st.markdown(
    f"**Components** (edges show as a gradient between two components)<br>{chips}",
    unsafe_allow_html=True,
)

# ── Annotated vignette ────────────────────────────────────────────────────────

out, cursor = [], 0
for start, end, parsed in placed:
    out.append(html.escape(vignette[cursor:start]).replace("\n", "<br>"))
    style, tip = label_style(parsed)
    seg = html.escape(vignette[start:end])
    out.append(
        f'<span style="{style}padding:1px 3px;border-radius:3px;" '
        f'title="{html.escape(tip)}">{seg}</span>'
    )
    cursor = end
out.append(html.escape(vignette[cursor:]).replace("\n", "<br>"))
vignette_html = "".join(out)

st.markdown(
    f'<div style="font-size:1.03rem;line-height:1.95;padding:18px 22px;'
    f'background:#fafafa;border:1px solid #e6e6e6;border-radius:8px;">'
    f'{vignette_html}</div>',
    unsafe_allow_html=True,
)

# ── Self-report items ─────────────────────────────────────────────────────────

st.divider()
st.subheader("Self-Report Items")

if self_report:
    for node in NODE_ORDER:
        items = self_report.get(node, [])
        if not items:
            continue
        color = COMPONENT_COLORS.get(
            node.replace("Negative Appraisals", "Appraisals")
               .replace("Maladaptive Strategies", "Strategies"),
            "#999"
        )
        item_lines = []
        for item in items:
            if isinstance(item, dict):
                item_lines.append(
                    f"<li style='margin-bottom:6px'>"
                    f"<span style='font-weight:600'>{item.get('key','')}:</span> {item.get('value','')}</li>"
                )
            else:
                item_lines.append(f"<li style='margin-bottom:6px'>{item}</li>")
        st.markdown(
            f"<div style='border-left:4px solid {color};padding:12px 18px;"
            f"margin-bottom:12px;background:#fafafa;border-radius:4px;'>"
            f"<div style='font-size:0.8rem;text-transform:uppercase;letter-spacing:0.06em;"
            f"color:{color};font-weight:700;margin-bottom:8px'>{node}</div>"
            f"<ul style='margin:0;padding-left:18px;font-size:1.1rem;line-height:1.8'>"
            f"{''.join(item_lines)}</ul></div>",
            unsafe_allow_html=True,
        )
else:
    st.info("No self-report data available.")

# ── Cognitive graph ───────────────────────────────────────────────────────────

st.divider()
st.subheader("Cognitive Formulation")

graph_col, table_col = st.columns([2, 1])

with graph_col:
    if agg_edges:
        fig = render_cognitive_graph(agg_edges)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No edge data available.")

with table_col:
    if agg_edges:
        st.markdown("**Edge weights**")
        edge_rows = [
            {"Edge": k.replace(" -- ", " → "), "Weight": round(v, 4)}
            for k, v in agg_edges.items()
        ]
        st.dataframe(pd.DataFrame(edge_rows), use_container_width=True, hide_index=True,
                     height=(len(edge_rows) + 1) * 35 + 3)

# ── Download ──────────────────────────────────────────────────────────────────

st.divider()


def build_printable_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Annotated Vignette — Persona 14</title>
<style>
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ font-family: Georgia, "Times New Roman", serif; margin: 40px; color: #1a1a1a; }}
  h1 {{ font-size: 1.4rem; }}
  .meta {{ font-size: 0.9rem; color: #555; margin-bottom: 14px; }}
  .legend {{ font-family: Arial, sans-serif; font-size: 0.85rem; margin-bottom: 20px; }}
  .legend span {{ padding: 2px 8px; margin-right: 8px; border-radius: 3px; }}
  .vignette {{ font-size: 1.05rem; line-height: 2.0; }}
  @page {{ margin: 2cm; }}
</style>
</head>
<body>
<h1>Annotated Vignette — Persona 14</h1>
<div class="meta">Source: {html.escape(source)} &nbsp;·&nbsp;
  Trauma type: {html.escape(str(demo.get("trauma_type", "?")))} &nbsp;·&nbsp;
  PCL-5: {html.escape(str(demo.get("pcl5", "?")))}</div>
<div class="legend">{chips}</div>
<div class="vignette">{vignette_html}</div>
</body>
</html>"""


st.download_button(
    "Download printable HTML",
    build_printable_html().encode("utf-8"),
    file_name="annotated_vignette_persona14.html",
    mime="text/html",
)
st.caption(
    "Open the downloaded file in a browser, then Ctrl+P → Save as PDF. "
    "Enable Background graphics in the print dialog so the colors appear."
)
