"""UMAP scatter at PERSONA-level (averaging across 11 models per persona-condition).
This removes the model-style confound and lets the trauma vs cognitive signature
structure show through clearly.

Output: 1 figure with two side-by-side panels (one per coloring scheme),
with the formulation story shown via cluster cohesion across conditions.
"""
import numpy as np, pandas as pd, json, pathlib, time
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Ellipse
import umap
from scipy.spatial import ConvexHull

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
    "axes.titlesize":11,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False})

t0 = time.time()
E = np.load("bge_gpu_embeddings.npy")
idx = pd.read_csv("bge_gpu_index.csv")
personas = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")["trauma_type"]

def sig_short(pid):
    nodes = personas.get(str(pid), {}).get("active_nodes", [])
    code = {"Triggers":"Tr","Memory":"Mem","Threat":"Th","Maladaptive Strategies":"Str","Negative Appraisals":"NA"}
    return "+".join(code[n] for n in sorted(nodes, key=lambda n: list(code).index(n)))

# Aggregate to (persona_id, condition) centroids: 500 personas x 3 conditions = 1500 points
agg_rows = []
for cond in ["full","no_formulation","zero_shot"]:
    sub = idx[idx["condition"] == cond]
    for pid, g in sub.groupby("persona_id"):
        centroid = E[g["emb_idx"].values].mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        agg_rows.append({"persona_id":pid, "condition":cond, "vec":centroid})
agg = pd.DataFrame(agg_rows)
V = np.stack(agg["vec"].values)
print(f"Aggregated centroids: {V.shape}")
agg["signature"] = agg["persona_id"].apply(sig_short)
agg["trauma"] = agg["persona_id"].map(demo_unique)

# Joint UMAP
print("Running UMAP on persona-centroids...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=0)
Z = reducer.fit_transform(V)
agg["x"] = Z[:,0]; agg["y"] = Z[:,1]
print(f"  done in {time.time()-t0:.1f}s")

# Top labels
N_TR, N_SG = 5, 5
top_traumas = agg["trauma"].value_counts().head(N_TR).index.tolist()
top_sigs    = agg["signature"].value_counts().head(N_SG).index.tolist()
TRAUMA_PALETTE = ["#d62728","#1f77b4","#2ca02c","#ff7f0e","#9467bd"]
SIG_PALETTE    = ["#d62728","#1f77b4","#2ca02c","#ff7f0e","#9467bd"]

# Short trauma names
trauma_short = {
    "Physical abuse by romantic partner":"Partner abuse",
    "Physical abuse by caregiver (childhood)":"Childhood abuse",
    "Accidentally caused serious injury to another":"Caused injury",
    "Assault":"Assault",
    "Civilian in war zone":"Civilian war",
    "Trauma to a loved one":"Loved-one trauma",
    "Sexual assault":"Sexual assault",
    "Combat":"Combat",
}

def short(name):
    return trauma_short.get(name, name[:15])

def draw_hull(ax, points, color, alpha=0.15):
    if len(points) < 3: return
    try:
        hull = ConvexHull(points)
        for simplex in hull.simplices:
            ax.plot(points[simplex,0], points[simplex,1], color=color, lw=0.8, alpha=0.7)
        ax.fill(points[hull.vertices,0], points[hull.vertices,1], color=color, alpha=alpha)
    except Exception:
        pass

CONDS = ["full","no_formulation","zero_shot"]
COND_TITLE = {"full":"\\textbf{Full}","no_formulation":"\\textbf{No-formulation}","zero_shot":"\\textbf{Zero-shot}"}

# ============================================================
# Figure: 2 rows (trauma / signature) x 3 cols (conditions)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(13, 8.0), sharex=True, sharey=True)

for ci, cond in enumerate(CONDS):
    sub = agg[agg["condition"] == cond].copy()

    # ---- Row 0: by trauma type ----
    ax = axes[0, ci]
    other = sub[~sub["trauma"].isin(top_traumas)]
    ax.scatter(other["x"], other["y"], s=12, c="#cccccc", alpha=0.5, linewidths=0, label=None)
    for i, t in enumerate(top_traumas):
        s = sub[sub["trauma"] == t]
        col = TRAUMA_PALETTE[i]
        ax.scatter(s["x"], s["y"], s=24, c=col, alpha=0.85, linewidths=0.4, edgecolors="white",
                   label=short(t) if ci == 0 else None)
        if len(s) >= 3:
            draw_hull(ax, s[["x","y"]].values, col, alpha=0.10)
    ax.set_title(f"{COND_TITLE[cond]} — by trauma type", loc="left", fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])

    # ---- Row 1: by cognitive signature ----
    ax = axes[1, ci]
    other = sub[~sub["signature"].isin(top_sigs)]
    ax.scatter(other["x"], other["y"], s=12, c="#cccccc", alpha=0.5, linewidths=0)
    for i, sg in enumerate(top_sigs):
        s = sub[sub["signature"] == sg]
        col = SIG_PALETTE[i]
        ax.scatter(s["x"], s["y"], s=24, c=col, alpha=0.85, linewidths=0.4, edgecolors="white",
                   label=sg if ci == 0 else None)
        if len(s) >= 3:
            draw_hull(ax, s[["x","y"]].values, col, alpha=0.10)
    ax.set_title(f"{COND_TITLE[cond]} — by cognitive signature", loc="left", fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])

# Legends below each row
axes[0,0].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333",
                 fontsize=8, ncol=1, title="Top-5 trauma types", title_fontsize=8.5)
axes[1,0].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333",
                 fontsize=8, ncol=1, title="Top-5 cognitive signatures", title_fontsize=8.5)

fig.suptitle("Persona-level UMAP of BGE embeddings: how the formulation reshapes cluster structure",
             fontsize=11.5, fontweight="semibold", y=1.0)
plt.tight_layout()
plt.savefig(FIG_DIR / "sens_umap_clusters.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_umap_clusters.svg", bbox_inches="tight")
plt.close()
print("saved sens_umap_clusters.pdf + .svg")

# ============================================================
# Companion: per-persona trajectories (centroid version)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.6))
ax.scatter(agg["x"], agg["y"], s=12, c="#eeeeee", alpha=0.5, linewidths=0)

rng = np.random.default_rng(7)
sample_pids = []
sample_traumas = ["Combat","Physical abuse by romantic partner","Sexual assault","Natural disaster"]
for trauma_substr in sample_traumas:
    cand = demo_unique[demo_unique.str.contains(trauma_substr, case=False, na=False)].index
    if len(cand) > 0:
        sample_pids.append(int(rng.choice(cand)))

PERSONA_COLORS = ["#d62728","#1f77b4","#2ca02c","#ff7f0e"]
COND_MARKER = {"full":"o","no_formulation":"s","zero_shot":"^"}

for pi, pid in enumerate(sample_pids):
    sub = agg[agg["persona_id"] == pid]
    col = PERSONA_COLORS[pi]
    for _, row in sub.iterrows():
        ax.scatter(row["x"], row["y"], s=120, c=col, marker=COND_MARKER[row["condition"]],
                   edgecolors="white", linewidths=1.5, alpha=0.9)
    # Connect zero-shot -> no-form -> full
    pts = {row["condition"]: (row["x"], row["y"]) for _, row in sub.iterrows()}
    for a, b in [("zero_shot","no_formulation"), ("no_formulation","full")]:
        x0, y0 = pts[a]; x1, y1 = pts[b]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2, alpha=0.6))
    # Label
    cx, cy = pts["full"]
    trauma_lab = demo_unique[pid] if pid in demo_unique.index else "?"
    sig_lab = sig_short(pid)
    label = f"P{pid}: {short(trauma_lab)}\n[{sig_lab}]"
    ax.annotate(label, xy=(cx, cy), xytext=(cx + 0.5, cy + 0.5),
                fontsize=8, color="black", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.92,
                          edgecolor=col, linewidth=1.2),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6))

from matplotlib.lines import Line2D
markers_leg = [Line2D([0],[0], marker=m, color="w", markerfacecolor="#444",
                       markeredgecolor="white", markersize=10, label=c.replace("_"," "))
               for c, m in COND_MARKER.items()]
ax.legend(handles=markers_leg, loc="upper right", frameon=True, framealpha=0.95,
          edgecolor="#333", fontsize=9, title="Condition")
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Per-persona vignette trajectories across conditions",
             loc="left", fontweight="semibold", fontsize=10.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "sens_umap_trajectories.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_umap_trajectories.svg", bbox_inches="tight")
plt.close()
print(f"saved sens_umap_trajectories.pdf + .svg; total {time.time()-t0:.1f}s")
