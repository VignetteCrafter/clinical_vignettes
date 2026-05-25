"""Recreate Figure 7 (trauma-stereotyping t-SNE grid) with BGE-base embeddings.

Per-cell (model x condition) t-SNE on BGE vignettes. Color the 7 trauma types
with the tightest zero-shot intra-trauma cosine similarity. Others gray.
"""
import numpy as np, pandas as pd, json, pathlib, time
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.manifold import TSNE
from scipy.spatial.distance import pdist

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
    "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False, "text.usetex":False})

t0 = time.time()
E = np.load("bge_gpu_embeddings.npy")
idx = pd.read_csv("bge_gpu_index.csv")
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")["trauma_type"]
idx["trauma"] = idx["persona_id"].map(demo_unique)

# Representative 4 models spanning the model-quality range (per user-study AI-attribution ranking)
MODELS = ["gpt-5.4", "gemini-2.5-pro", "claude-sonnet-4-6", "deepseek-chat"]
CONDS = ["full", "no_formulation", "zero_shot"]
COND_TITLE = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}

# Find the 7 trauma types with tightest zero-shot intra-trauma similarity
# (averaged over the 4 models)
print("Selecting top-7 tightest zero-shot trauma clusters...")
trauma_scores = {}
zs = idx[(idx["condition"]=="zero_shot") & (idx["model"].isin(MODELS))]
for t, g in zs.groupby("trauma"):
    if len(g) < 8: continue
    vecs = E[g["emb_idx"].values]
    # mean pairwise cosine (vecs are normalized) = mean dot product over upper triangle
    S = vecs @ vecs.T
    iu = np.triu_indices(len(vecs), k=1)
    trauma_scores[t] = float(S[iu].mean())
top_traumas = sorted(trauma_scores, key=trauma_scores.get, reverse=True)[:7]
print("Top-7 trauma types (tightest zero-shot clusters):")
for t in top_traumas:
    print(f"  {trauma_scores[t]:.4f}  {t}")

# Short labels for legend
def short(name):
    sh = {
        "Physical abuse by romantic partner":"Partner abuse",
        "Physical abuse by caregiver (childhood)":"Childhood abuse",
        "Accidentally caused serious injury to another":"Caused injury",
        "Sexual assault":"Sexual assault",
        "Civilian in war zone":"Civilian war",
        "Trauma to a loved one":"Loved-one trauma",
        "Assault":"Assault",
        "Combat":"Combat",
        "Refugee":"Refugee",
        "Natural disaster":"Nat. disaster",
        "Mugging or robbery":"Mugging",
        "Captivity":"Captivity",
        "Torture":"Torture",
        "Life-threatening accident":"LT accident",
        "Life-threatening illness":"LT illness",
        "Life-threatening motor vehicle collision":"LT MVC",
        "Toxic chemical exposure":"Toxic exposure",
        "Witnessed domestic violence (childhood)":"Childhood DV",
        "Stalking":"Stalking",
        "Rape":"Rape",
        "Witnessed other trauma":"Witnessed",
        "Child's life-threatening illness":"Child illness",
        "Man-made disaster":"Man-made dis.",
        "Police violence":"Police violence",
        "Bomb Disposal Technician":"Bomb tech",
        "Military":"Military",
        "Trauma to a loved one (combat)":"Loved-one (combat)",
        "Relief worker in war zone":"Relief war",
    }
    return sh.get(name, name[:16])

# Color palette - distinct, high contrast
PALETTE = ["#e41a1c","#377eb8","#4daf4a","#984ea3","#ff7f00","#a65628","#f781bf"]
trauma_color = {t: PALETTE[i] for i, t in enumerate(top_traumas)}

# ============================================================
# Compute per-cell t-SNE
# ============================================================
fig, axes = plt.subplots(len(MODELS), len(CONDS), figsize=(11, 13), sharex=False, sharey=False)
for mi, mdl in enumerate(MODELS):
    for ci, cond in enumerate(CONDS):
        ax = axes[mi, ci]
        sub = idx[(idx["model"]==mdl) & (idx["condition"]==cond)].reset_index(drop=True)
        vecs = E[sub["emb_idx"].values]
        # t-SNE
        ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0,
                  metric="cosine", n_jobs=4)
        Z = ts.fit_transform(vecs)
        sub["x"] = Z[:,0]; sub["y"] = Z[:,1]
        # Background (non-top traumas)
        other = sub[~sub["trauma"].isin(top_traumas)]
        ax.scatter(other["x"], other["y"], s=8, c="#d8d8d8", alpha=0.5, linewidths=0)
        # Top-7
        for t in top_traumas:
            s = sub[sub["trauma"] == t]
            ax.scatter(s["x"], s["y"], s=18, c=trauma_color[t], alpha=0.85,
                       linewidths=0.3, edgecolors="white")
        ax.set_xticks([]); ax.set_yticks([])
        if mi == 0:
            ax.set_title(COND_TITLE[cond], fontsize=11, fontweight="semibold", pad=8)
        if ci == 0:
            ax.set_ylabel(f"\\texttt{{{mdl}}}".replace("\\texttt{","").replace("}",""),
                          fontsize=9.5, fontweight="semibold", labelpad=10)
        print(f"  done {mdl}/{cond} ({time.time()-t0:.0f}s)", flush=True)

# Shared legend below the grid
from matplotlib.lines import Line2D
leg_handles = [Line2D([0],[0], marker="o", color="w", markerfacecolor=trauma_color[t],
                       markeredgecolor="white", markersize=8, label=short(t))
               for t in top_traumas]
leg_handles.append(Line2D([0],[0], marker="o", color="w", markerfacecolor="#d8d8d8",
                           markeredgecolor="white", markersize=8, label="22 other trauma types"))
fig.legend(handles=leg_handles, loc="lower center", ncol=4, frameon=True, framealpha=0.95,
           edgecolor="#333", fontsize=9, bbox_to_anchor=(0.5, -0.02),
           columnspacing=1.2, handletextpad=0.4)

plt.tight_layout(rect=[0, 0.04, 1, 1.0])
plt.savefig(FIG_DIR / "trauma_stereotyping_bge.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "trauma_stereotyping_bge.svg", bbox_inches="tight")
plt.close()
print(f"\nsaved trauma_stereotyping_bge.pdf in {time.time()-t0:.0f}s")
