"""
Home.py — FORMA landing page.
"""

import sys
from pathlib import Path

_STREAMLIT_APP_DIR = str(Path(__file__).parent.resolve())
sys.path.insert(0, _STREAMLIT_APP_DIR)

import streamlit as st
from utils.loader import get_experiments, get_personas

st.set_page_config(
    page_title="FORMA",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Title ──────────────────────────────────────────────────────────────────────

st.title("FORMA")
st.markdown(
    "<p style='color:#2e6da4;font-size:1.1rem;margin-top:-12px'>"
    "A framework for generating clinical vignettes grounded in cognitive theory.</p>",
    unsafe_allow_html=True,
)

st.divider()

# ── Abstract ───────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style="background:#f0f6ff;border-left:5px solid #2e6da4;
                padding:20px 28px;border-radius:6px;font-size:1.05rem;line-height:1.8;">
    Large language models can generate fluent clinical case vignettes, but fluency alone
    does not ensure fidelity to a specifiable clinical structure. We introduce <strong>FORMA</strong>,
    a theory-grounded framework that compiles a cognitive model of a disorder into a
    directed weighted graph, samples a person-specific configuration of that graph, and
    validates whether the generated vignette preserves the specified components and causal links.
    <br><br>
    We instantiate FORMA on <strong>Posttraumatic Stress Disorder</strong> using the Ehlers &amp; Clark
    cognitive model, generating <strong>16,500 vignettes</strong> across 500 personas, 11 generation
    models, and three ablation conditions. Evaluation combines an external edge-recovery
    probe, two clinical experts, a scaled LLM judge, and a clinician user study with
    <strong>100 licensed practitioners</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ── E&C Model + Pipeline ───────────────────────────────────────────────────────

col_model, col_pipeline = st.columns(2, gap="large")

NODE_COLORS = {
    "Triggers":             "#E0A100",
    "Memory":               "#3B7DD8",
    "Negative Appraisals":  "#9B59B6",
    "Threat":               "#E04A4A",
    "Maladaptive Strategies": "#2E9E55",
}
NODE_ROLES = {
    "Triggers":             "Situational or internal cues that activate trauma memory",
    "Memory":               "Fragmented, poorly contextualised trauma memories",
    "Negative Appraisals":  "Distorted meanings assigned to the trauma or its aftermath",
    "Threat":               "Persistent sense of current danger",
    "Maladaptive Strategies": "Avoidance, suppression, and safety behaviours",
}

with col_model:
    st.subheader("Ehlers & Clark Cognitive Model")
    for node, role in NODE_ROLES.items():
        color = NODE_COLORS[node]
        st.markdown(
            f"<div style='border-left:4px solid {color};padding:8px 14px;"
            f"margin-bottom:8px;background:#fafafa;border-radius:4px;'>"
            f"<span style='font-weight:700;color:{color}'>{node}</span>"
            f"<span style='color:#444;font-size:0.95rem'> — {role}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        "<p style='color:#666;font-size:0.9rem;margin-top:10px'>"
        "Directed edges capture the causal relationships that shape each persona's "
        "individual cognitive formulation.</p>",
        unsafe_allow_html=True,
    )

PIPELINE_STEPS = [
    ("#2e6da4", "1 — Persona Crafter",
     "Compiles person-specific self-report items from the weighted cognitive graph and demographic profile."),
    ("#2e9e55", "2 — Vignette Crafter",
     "Writes a clinical vignette that reflects the demographics, self-report items, and cognitive formulation."),
    ("#e0a100", "3 — Validator",
     "Checks that the vignette preserves required edges and excludes forbidden edges. Returns structured feedback on failure."),
    ("#e04a4a", "4 — Retry loop",
     "On a FAIL verdict the vignette is revised using the validator's feedback, repeating up to max_retries times."),
]

with col_pipeline:
    st.subheader("Generation Pipeline")
    for color, title, desc in PIPELINE_STEPS:
        st.markdown(
            f"<div style='border-left:4px solid {color};padding:8px 14px;"
            f"margin-bottom:8px;background:#fafafa;border-radius:4px;'>"
            f"<span style='font-weight:700;color:{color}'>{title}</span>"
            f"<br><span style='color:#444;font-size:0.95rem'>{desc}</span></div>",
            unsafe_allow_html=True,
        )

st.divider()

# ── Corpus stats ───────────────────────────────────────────────────────────────

st.subheader("Corpus")

experiments     = get_experiments()
total_vignettes = sum(len(get_personas(e["path"])) for e in experiments)
conditions      = sorted({e["condition"] for e in experiments})
models          = sorted({e["model"] for e in experiments})

stats = [
    ("16,500", "Vignettes"),
    ("500",    "Personas"),
    (str(len(models)),     "Models"),
    (str(len(conditions)), "Conditions"),
]
cols = st.columns(4)
for col, (val, label) in zip(cols, stats):
    col.markdown(
        f"<div style='background:#1a3a5c;border-radius:8px;padding:20px;text-align:center;'>"
        f"<div style='font-size:2rem;font-weight:700;color:white'>{val}</div>"
        f"<div style='font-size:0.9rem;color:#c8dff5;margin-top:4px'>{label}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

st.divider()

# ── Navigation ─────────────────────────────────────────────────────────────────

st.subheader("Navigation")

nav = [
    ("🔬", "Experiments",      "#2e6da4", "Browse vignettes by condition and model; select a persona."),
    ("🧠", "Persona",          "#9B59B6", "Demographics, self-report items, and cognitive formulation graph."),
    ("📄", "Vignette",         "#2e9e55", "Read the generated vignette for the selected persona."),
    ("🎨", "Annotated Example","#e0a100", "Expert-annotated vignette with Ehlers & Clark components highlighted."),
]
nav_cols = st.columns(4)
for col, (icon, title, color, desc) in zip(nav_cols, nav):
    col.markdown(
        f"<div style='border-top:4px solid {color};padding:16px;background:#fafafa;border-radius:6px;height:100%'>"
        f"<div style='font-size:1.6rem'>{icon}</div>"
        f"<div style='font-weight:700;font-size:1rem;margin:6px 0 4px 0'>{title}</div>"
        f"<div style='color:#555;font-size:0.88rem'>{desc}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
