"""
1_Experiments.py — browse experiment runs by condition and select a persona.
"""

import logging
import sys
from pathlib import Path

_STREAMLIT_APP_DIR = str(Path(__file__).parent.parent.resolve())
sys.path.insert(0, _STREAMLIT_APP_DIR)

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

from utils.loader import get_experiments, get_personas, load_persona

st.set_page_config(page_title="Experiments", layout="wide")
st.title("Experiments")


@st.cache_data(ttl=0)
def _build_persona_table(experiment_dir_str: str) -> pd.DataFrame:
    rows = []
    for p in get_personas(Path(experiment_dir_str)):
        try:
            data = load_persona(p["path"])
        except Exception as e:
            logger.warning("Failed to load persona %s: %s", p["path"], e)
            continue
        demo = data.get("demographics", {})
        vs   = data.get("validation_summary", {})
        rows.append({
            "Persona ID":  data.get("persona_id", p["persona_id"]),
            "Age":         demo.get("age", ""),
            "Gender":      demo.get("gender", ""),
            "Trauma Type": demo.get("trauma_type", ""),
            "PCL-5":       demo.get("pcl5", ""),
            "Attempts":    vs.get("attempts", ""),
            "Passed":      "Yes" if vs.get("ultimately_passed") else "No",
            "_path":       str(p["path"]),
            "_persona_id": p["persona_id"],
        })
    return pd.DataFrame(rows)


experiments = get_experiments()

if not experiments:
    st.info("No experiments found.")
    st.stop()

selected_pid = st.session_state.get("persona_id")
if selected_pid:
    st.success(
        f"Persona **{selected_pid}** selected — navigate to **Persona** or **Vignette** to view."
    )

# ── Condition dropdown ────────────────────────────────────────────────────────

conditions = sorted({e["condition"] for e in experiments})
condition = st.selectbox("Condition", conditions)
filtered  = [e for e in experiments if e["condition"] == condition]

st.markdown(f"**{len(filtered)} model(s)** for condition `{condition}`")

# ── One expander per model ────────────────────────────────────────────────────

for exp in filtered:
    model = exp.get("model", exp["name"])
    with st.expander(f"**{model}**", expanded=False):

        df = _build_persona_table(str(exp["path"]))
        if df.empty:
            st.warning("No persona data found.")
            continue

        display_cols = ["Persona ID", "Age", "Gender", "Trauma Type", "PCL-5", "Attempts", "Passed"]

        event = st.dataframe(
            df[display_cols],
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"tbl_{exp['name']}",
        )

        rows_sel = event.selection.get("rows", [])
        if rows_sel:
            row       = df.iloc[rows_sel[0]]
            pid       = row["_persona_id"]
            ppath     = row["_path"]
            persona_data = load_persona(Path(ppath))
            st.session_state["experiment_path"] = str(exp["path"])
            st.session_state["persona_id"]      = pid
            st.session_state["persona_data"]    = persona_data
            st.success(f"Persona **{pid}** selected — navigate to **Persona** or **Vignette**.")
