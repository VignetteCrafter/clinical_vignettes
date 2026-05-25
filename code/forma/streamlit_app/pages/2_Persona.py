"""
2_Persona.py — demographics, self-report items, and cognitive
formulation for the selected patient.
"""

import sys
from pathlib import Path

_STREAMLIT_APP_DIR = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, _STREAMLIT_APP_DIR)

import pandas as pd
import streamlit as st

from components.graph import render_cognitive_graph
from components.sidebar import render_sidebar_selector

st.set_page_config(page_title="Persona", layout="wide")

experiment_dir, persona_data = render_sidebar_selector()

if persona_data is None:
    st.info("Select an experiment and persona from the sidebar to begin.")
    st.stop()

demo        = persona_data.get("demographics", {})
self_report = persona_data.get("self_report", {})
agg_edges   = persona_data.get("agg_edges", {})
persona_id  = persona_data.get("persona_id", "?")

st.title(f"Persona {persona_id}")

# ── Demographics ───────────────────────────────────────────────────────────

st.markdown("#### Demographics")

demo_fields = [
    ("Age",                 demo.get("age", "N/A")),
    ("Gender",              demo.get("gender", "N/A")),
    ("Ethnicity",           demo.get("ethnicity", "N/A")),
    ("Relationship Status", demo.get("relationship_status", "N/A")),
    ("Occupation",          demo.get("occupation", "N/A")),
    ("Trauma Type",         demo.get("trauma_type", "N/A")),
    ("PCL-5",               demo.get("pcl5", "N/A")),
]

demo_html = "".join(
    f"<span style='margin-right:2.5rem;display:inline-block;margin-bottom:0.8rem'>"
    f"<span style='font-size:0.8rem;color:#888;display:block;text-transform:uppercase;letter-spacing:0.04em'>{label}</span>"
    f"<span style='font-size:1.15rem;font-weight:600'>{value}</span></span>"
    for label, value in demo_fields
)
st.markdown(
    f"<div style='display:flex;flex-wrap:wrap;padding:0.75rem 0 0.5rem 0'>{demo_html}</div>",
    unsafe_allow_html=True,
)

# ── Self-report items ──────────────────────────────────────────────────────

st.divider()
st.markdown("#### Self-Report Items")

NODE_ORDER = [
    "Triggers",
    "Memory",
    "Negative Appraisals",
    "Threat",
    "Maladaptive Strategies",
]

if self_report:
    NODE_COLORS = {
        "Triggers":             "#E0A100",
        "Memory":               "#3B7DD8",
        "Negative Appraisals":  "#9B59B6",
        "Threat":               "#E04A4A",
        "Maladaptive Strategies": "#2E9E55",
    }
    for node in NODE_ORDER:
        items = self_report.get(node, [])
        if not items:
            continue
        color = NODE_COLORS.get(node, "#999")
        item_lines = []
        for item in items:
            if isinstance(item, dict):
                key = item.get("key", "")
                val = item.get("value", "")
                item_lines.append(
                    f"<li style='margin-bottom:6px'>"
                    f"<span style='font-weight:600'>{key}:</span> {val}</li>"
                )
            else:
                item_lines.append(f"<li style='margin-bottom:6px'>{item}</li>")
        items_html = "".join(item_lines)
        st.markdown(
            f"""<div style='border-left:4px solid {color};padding:12px 18px;
                margin-bottom:12px;background:#fafafa;border-radius:4px;'>
                <div style='font-size:0.8rem;text-transform:uppercase;letter-spacing:0.06em;
                color:{color};font-weight:700;margin-bottom:8px'>{node}</div>
                <ul style='margin:0;padding-left:18px;font-size:1.15rem;line-height:1.8'>{items_html}</ul>
            </div>""",
            unsafe_allow_html=True,
        )
else:
    st.info("No self-report data available for this persona.")

# ── Cognitive formulation ──────────────────────────────────────────────────

st.divider()
st.subheader("Cognitive Formulation")

graph_col, table_col = st.columns([2, 1])

with graph_col:
    if agg_edges:
        fig = render_cognitive_graph(agg_edges)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No aggregated edge data available.")

with table_col:
    if agg_edges:
        st.markdown("**Edge weights**")
        edge_rows = [
            {"Edge": k.replace(" -- ", " → "), "Weight": round(v, 4)}
            for k, v in agg_edges.items()
        ]
        if edge_rows:
            st.dataframe(pd.DataFrame(edge_rows), use_container_width=True, hide_index=True,
                         height=(len(edge_rows) + 1) * 35 + 3)
        else:
            st.info("All edge weights are zero.")
