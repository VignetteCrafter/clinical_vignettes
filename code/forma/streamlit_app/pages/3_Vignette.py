"""
3_Vignette.py — final vignette for the selected persona.
"""

import sys
from pathlib import Path

_STREAMLIT_APP_DIR = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, _STREAMLIT_APP_DIR)

import streamlit as st

from components.sidebar import render_sidebar_selector

st.set_page_config(page_title="Vignette", layout="wide")

experiment_dir, persona_data = render_sidebar_selector()

if persona_data is None:
    st.info("Select an experiment and persona from the sidebar to begin.")
    st.stop()

vignette   = persona_data.get("vignette", "")
persona_id = persona_data.get("persona_id", "?")

st.title(f"Vignette — Persona {persona_id}")

if vignette:
    st.markdown(
        f"""<div style="background:#f0f4f8;border-left:4px solid #3498db;
            padding:20px 24px;border-radius:6px;font-size:16px;line-height:1.7;">
            {vignette}</div>""",
        unsafe_allow_html=True,
    )
else:
    st.info("No vignette available.")
