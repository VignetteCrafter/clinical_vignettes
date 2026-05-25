"""Visualizations for the three sensitivity analyses."""
import pandas as pd, numpy as np, pathlib
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import ttest_rel

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")
SVG_DIR.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans","font.size": 10,
    "axes.titlesize": 11,"axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True,"grid.alpha": 0.25,"grid.linewidth": 0.5,
})

COND_COLOR = {"full": "#2E5C8A", "no_formulation": "#E08E45", "zero_shot": "#A03830"}
COND_LBL = {"full": "Full", "no_formulation": "No-form.", "zero_shot": "Zero-shot"}

# ============================================================
# Figure 1: Edge-weight threshold sensitivity (S.1)
# ============================================================
df = pd.read_csv("sensitivity_edge_threshold.csv")
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2), sharex=True)
for cond in ["full", "no_formulation", "zero_shot"]:
    sub = df[df["condition"] == cond].sort_values("threshold")
    ax[0].plot(sub["threshold"], sub["MCC"], "o-", color=COND_COLOR[cond],
               label=COND_LBL[cond], linewidth=1.8, markersize=6)
    ax[1].plot(sub["threshold"], sub["F1"], "o-", color=COND_COLOR[cond],
               linewidth=1.8, markersize=6)
ax[0].axhline(0, color="#888", linestyle=(0, (4, 4)), linewidth=0.8, alpha=0.7)
ax[0].set_xlabel("Edge-weight threshold $t$ (gold $:=$ $w>t$)")
ax[1].set_xlabel("Edge-weight threshold $t$")
ax[0].set_ylabel("Matthews correlation (MCC)")
ax[1].set_ylabel("F1 score")
ax[0].set_title("(a) Edge-recovery MCC vs threshold", loc="left", fontweight="semibold")
ax[1].set_title("(b) Edge-recovery F1 vs threshold", loc="left", fontweight="semibold")
ax[0].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
ax[0].set_ylim(-0.1, 0.5); ax[1].set_ylim(0.2, 0.8)
plt.tight_layout()
plt.savefig(FIG_DIR / "sens_edge_threshold.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_edge_threshold.svg", bbox_inches="tight")
plt.close()
print("saved sens_edge_threshold.pdf + .svg")

# ============================================================
# Figure 2: Per-judge component recovery (S.2)
# ============================================================
jdf = pd.read_csv("sensitivity_judge_component.csv")
judges = ["Opus", "DSpro", "Flash"]
comps_order = ["Triggers", "Neg.Appraisals", "Memory", "Threat", "Mal.Strategies"]
piv = jdf.pivot_table(index=["condition", "component"], columns="judge", values="MCC").reset_index()
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
for i, cond in enumerate(["full", "no_formulation", "zero_shot"]):
    sub = piv[piv["condition"] == cond].set_index("component").reindex(comps_order)
    x = np.arange(len(comps_order))
    width = 0.27
    for j, judge in enumerate(judges):
        ax[i].bar(x + (j - 1) * width, sub[judge], width, label=judge,
                  color={"Opus": "#5C8AA0", "DSpro": "#A07050", "Flash": "#7AA050"}[judge],
                  edgecolor="white", linewidth=0.5)
    ax[i].axhline(0, color="#444", linewidth=0.7)
    ax[i].set_xticks(x)
    ax[i].set_xticklabels([c.replace(".", ".\n") for c in comps_order], fontsize=8.5)
    ax[i].set_title(f"({chr(97+i)}) {COND_LBL[cond]}", loc="left", fontweight="semibold")
    ax[i].set_ylim(-0.25, 0.75)
    if i == 0:
        ax[i].set_ylabel("MCC vs prompted active\\_nodes")
    if i == 2:
        ax[i].legend(loc="upper right", frameon=True, framealpha=0.95,
                     edgecolor="#333", fontsize=9, title="Judge")
plt.tight_layout()
plt.savefig(FIG_DIR / "sens_judge_component.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_judge_component.svg", bbox_inches="tight")
plt.close()
print("saved sens_judge_component.pdf + .svg")

# ============================================================
# Figure 3: Embedding sensitivity (S.3)
# ============================================================
bge = pd.read_csv("bge_gpu_per_persona_sim.csv")
# MPNet original data we have via cluster_pairwise_by_condition.csv? Or use the reported means.
# Let's compute MPNet from the original analysis if cached, else use reported per-condition means
mpnet_means = {"full": 0.791, "no_formulation": 0.770, "zero_shot": 0.742}
mpnet_sd = {"full": 0.025, "no_formulation": 0.025, "zero_shot": 0.025}  # approximate; original data not loaded here

# Build a side-by-side comparison
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))

# Panel (a): Distribution comparison (BGE only since MPNet per-persona not loaded here)
for cond in ["full", "no_formulation", "zero_shot"]:
    s = bge[bge["condition"] == cond]["mean_sim"]
    ax[0].hist(s, bins=30, alpha=0.55, color=COND_COLOR[cond],
               label=f"{COND_LBL[cond]} ($\\mu$={s.mean():.3f})", edgecolor="white", linewidth=0.4)
ax[0].set_xlabel("Within-persona cross-model mean cosine similarity (BGE)")
ax[0].set_ylabel("Number of personas")
ax[0].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
ax[0].set_title("(a) BGE per-persona similarity distribution", loc="left", fontweight="semibold")

# Panel (b): Effect-size comparison MPNet vs BGE
contrasts = ["Full vs Zero-shot", "Full vs No-form.", "No-form. vs Zero-shot"]
mpnet_dz = [1.41, 0.73, 0.85]
# Compute BGE d_z
piv = bge.pivot_table(index="persona_id", columns="condition", values="mean_sim").dropna()
bge_dz = []
for a, b in [("full", "zero_shot"), ("full", "no_formulation"), ("no_formulation", "zero_shot")]:
    diff = piv[a] - piv[b]
    bge_dz.append(diff.mean() / diff.std(ddof=1))
x = np.arange(len(contrasts))
width = 0.38
b1 = ax[1].bar(x - width/2, mpnet_dz, width, label="MPNet (body)", color="#7A7AA0",
               edgecolor="white", linewidth=0.5)
b2 = ax[1].bar(x + width/2, bge_dz, width, label="BGE (sensitivity)", color="#2E5C8A",
               edgecolor="white", linewidth=0.5)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax[1].text(bar.get_x() + bar.get_width()/2, h + 0.03, f"{h:+.2f}",
                   ha="center", fontsize=8, color="#222")
ax[1].set_xticks(x)
ax[1].set_xticklabels(contrasts, fontsize=8.5, rotation=10, ha="right")
ax[1].set_ylabel("Paired Cohen's $d_z$ (persona-level)")
ax[1].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
ax[1].set_title("(b) Effect-size replication across encoders", loc="left", fontweight="semibold")
ax[1].set_ylim(0, 2.0)
ax[1].axhline(0.8, color="#888", linestyle=(0, (4, 4)), linewidth=0.6, alpha=0.6)
ax[1].text(2.4, 0.82, "large effect", fontsize=7.5, color="#666", style="italic", ha="right")

plt.tight_layout()
plt.savefig(FIG_DIR / "sens_embedding.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_embedding.svg", bbox_inches="tight")
plt.close()
print("saved sens_embedding.pdf + .svg")

print("\nBGE per-condition stats:")
print(bge.groupby("condition")["mean_sim"].agg(["mean", "std", "count"]).to_string())
print(f"\nBGE d_z: full-vs-zs = {bge_dz[0]:+.3f}, full-vs-noform = {bge_dz[1]:+.3f}, noform-vs-zs = {bge_dz[2]:+.3f}")
