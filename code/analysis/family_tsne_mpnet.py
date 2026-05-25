"""Per-cell t-SNE 3-tier grid using ORIGINAL MPNet embeddings (replication of
   the BGE tier figure with the body's encoder).

Output: trauma_stereotyping_tiers_mpnet.pdf
"""
import numpy as np, pandas as pd, json, pathlib, time
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.manifold import TSNE

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
    "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False, "text.usetex":False})

t0 = time.time()
print("Loading MPNet embeddings + parquet index...", flush=True)
E = np.load(r"data/analysis/embeddings_mpnet.npy")
# Index: row order in parquet matches row order in npy
idx = pd.read_parquet(r"data/analysis/all_vignettes.parquet")
idx = idx.reset_index(drop=True)
idx["emb_idx"] = idx.index
# L2 normalize
norms = np.linalg.norm(E, axis=1, keepdims=True)
E = E / np.where(norms > 0, norms, 1.0)
print(f"  E: {E.shape}, idx: {len(idx)}")

demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")["trauma_type"]
idx["trauma"] = idx["persona_id"].map(demo_unique)

# Tiers (same as BGE figure)
FAMILY_MEMBERS = {
    "Large":  ["gpt-5.4","claude-sonnet-4-6","deepseek-reasoner","gemini-2.5-pro"],
    "Mid":    ["gpt-5.4-mini","claude-haiku-4-5","deepseek-chat","gemini-2.5-flash"],
    "Small":  ["qwen2.5-32b","qwen3.6-35b"],
}
TIERS = list(FAMILY_MEMBERS.keys())
model_to_family = {m: f for f, ms in FAMILY_MEMBERS.items() for m in ms}
idx["family"] = idx["model"].map(model_to_family)

CONDS = ["full","no_formulation","zero_shot"]
COND_TITLE = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}

# Find top-7 trauma types tightest in zero-shot (MPNet)
zs = idx[idx["condition"]=="zero_shot"]
trauma_scores = {}
for t, g in zs.groupby("trauma"):
    if len(g) < 10: continue
    v = E[g["emb_idx"].values]
    S = v @ v.T
    iu = np.triu_indices(len(v), k=1)
    trauma_scores[t] = float(S[iu].mean())
top_trauma = sorted(trauma_scores, key=trauma_scores.get, reverse=True)[:7]
print("Top-7 (MPNet):")
for t in top_trauma:
    print(f"  {trauma_scores[t]:.4f}  {t}")

PALETTE = ["#e41a1c","#377eb8","#4daf4a","#984ea3","#ff7f00","#a65628","#f781bf"]
trauma_color = {t: PALETTE[i] for i, t in enumerate(top_trauma)}

trauma_short = {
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
    "Witnessed domestic violence (childhood)":"Childhood DV",
    "Stalking":"Stalking",
    "Rape":"Rape",
    "Witnessed other trauma":"Witnessed",
    "Child's life-threatening illness":"Child illness",
    "Man-made disaster":"Man-made dis.",
    "Police violence":"Police violence",
    "Military":"Military",
    "Toxic chemical exposure":"Toxic exposure",
    "Relief worker in war zone":"Relief war",
}
short = lambda n: trauma_short.get(n, n[:16])

fig, axes = plt.subplots(len(TIERS), len(CONDS), figsize=(11, 10.0))
for fi, fam in enumerate(TIERS):
    for ci, cond in enumerate(CONDS):
        ax = axes[fi, ci]
        sub = idx[(idx["family"]==fam) & (idx["condition"]==cond)].reset_index(drop=True)
        vecs = E[sub["emb_idx"].values]
        if len(sub) > 1000:
            samp = sub.sample(1000, random_state=42).reset_index(drop=True)
            vecs = E[samp["emb_idx"].values]
            sub = samp
        ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0,
                  metric="cosine", n_jobs=4)
        Z = ts.fit_transform(vecs)
        sub["x"] = Z[:,0]; sub["y"] = Z[:,1]
        other = sub[~sub["trauma"].isin(top_trauma)]
        ax.scatter(other["x"], other["y"], s=4, c="#d8d8d8", alpha=0.45, linewidths=0)
        for t in top_trauma:
            s = sub[sub["trauma"] == t]
            ax.scatter(s["x"], s["y"], s=12, c=trauma_color[t], alpha=0.85,
                       linewidths=0.25, edgecolors="white")
        ax.set_xticks([]); ax.set_yticks([])
        if fi == 0:
            ax.set_title(COND_TITLE[cond], fontsize=10.5, fontweight="semibold", pad=6)
        if ci == 0:
            ax.set_ylabel(fam, fontsize=10, fontweight="semibold", labelpad=8)
        print(f"  {fam}/{cond} done ({time.time()-t0:.0f}s)", flush=True)

from matplotlib.lines import Line2D
leg_handles = [Line2D([0],[0], marker="o", color="w", markerfacecolor=trauma_color[t],
                       markeredgecolor="white", markersize=8, label=short(t))
               for t in top_trauma]
leg_handles.append(Line2D([0],[0], marker="o", color="w", markerfacecolor="#d8d8d8",
                           markeredgecolor="white", markersize=8, label="22 other trauma types"))
fig.legend(handles=leg_handles, loc="lower center", ncol=4, frameon=True, framealpha=0.95,
           edgecolor="#333", fontsize=9, bbox_to_anchor=(0.5, -0.012),
           columnspacing=1.2, handletextpad=0.4)
plt.tight_layout(rect=[0, 0.025, 1, 1.0])
plt.savefig(FIG_DIR / "trauma_stereotyping_tiers_mpnet.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "trauma_stereotyping_tiers_mpnet.svg", bbox_inches="tight")
plt.close()
print(f"\nsaved trauma_stereotyping_tiers_mpnet.pdf in {time.time()-t0:.0f}s")
