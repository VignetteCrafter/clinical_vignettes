"""Per-cell t-SNE grids at MODEL-FAMILY level, in BGE embedding space.
   Two figures: (a) colored by trauma type, (b) colored by cognitive signature.
   Five families x three conditions = 15 panels each.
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
E = np.load("bge_gpu_embeddings.npy")
idx = pd.read_csv("bge_gpu_index.csv")
personas = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")["trauma_type"]
idx["trauma"] = idx["persona_id"].map(demo_unique)

def sig_short(pid):
    nodes = personas.get(str(pid), {}).get("active_nodes", [])
    code = {"Triggers":"Tr","Memory":"Mem","Threat":"Th","Maladaptive Strategies":"Str","Negative Appraisals":"NA"}
    return "+".join(code[n] for n in sorted(nodes, key=lambda n: list(code).index(n)))
idx["signature"] = idx["persona_id"].apply(sig_short)

# Model capability tiers (large / mid / small)
FAMILY_MEMBERS = {
    "Large":  ["gpt-5.4","claude-sonnet-4-6","deepseek-reasoner","gemini-2.5-pro"],
    "Mid":    ["gpt-5.4-mini","claude-haiku-4-5","deepseek-chat","gemini-2.5-flash"],
    "Small":  ["qwen2.5-32b","qwen3.6-35b"],
}
FAMILIES = list(FAMILY_MEMBERS.keys())
model_to_family = {m: f for f, ms in FAMILY_MEMBERS.items() for m in ms}
idx["family"] = idx["model"].map(model_to_family)

CONDS = ["full","no_formulation","zero_shot"]
COND_TITLE = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}

# Find top-7 trauma types tightest in zero-shot (across all families)
print("Picking top-7 trauma + top-7 signatures...")
zs = idx[idx["condition"]=="zero_shot"]
trauma_scores = {}
for t, g in zs.groupby("trauma"):
    if len(g) < 10: continue
    v = E[g["emb_idx"].values]
    S = v @ v.T
    iu = np.triu_indices(len(v), k=1)
    trauma_scores[t] = float(S[iu].mean())
top_trauma = sorted(trauma_scores, key=trauma_scores.get, reverse=True)[:7]

# Top-7 most common signatures (by total persona count)
top_sig = idx["signature"].value_counts().head(7).index.tolist()
print(f"Top trauma: {[s[:15] for s in top_trauma]}")
print(f"Top signatures: {top_sig}")

PALETTE = ["#e41a1c","#377eb8","#4daf4a","#984ea3","#ff7f00","#a65628","#f781bf"]
trauma_color = {t: PALETTE[i] for i, t in enumerate(top_trauma)}
sig_color    = {s: PALETTE[i] for i, s in enumerate(top_sig)}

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

def make_grid(label_col, label_palette, label_top, label_short, label_title, fname, suptitle, legend_others):
    """Render a 5-family x 3-condition t-SNE grid colored by label_col."""
    fig, axes = plt.subplots(len(FAMILIES), len(CONDS), figsize=(11, 10.0))
    for fi, fam in enumerate(FAMILIES):
        for ci, cond in enumerate(CONDS):
            ax = axes[fi, ci]
            sub = idx[(idx["family"]==fam) & (idx["condition"]==cond)].reset_index(drop=True)
            vecs = E[sub["emb_idx"].values]
            # Subsample if too many points (for t-SNE speed and clarity)
            if len(sub) > 1000:
                samp = sub.sample(1000, random_state=42).reset_index(drop=True)
                vecs = E[samp["emb_idx"].values]
                sub = samp
            ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=0,
                      metric="cosine", n_jobs=4)
            Z = ts.fit_transform(vecs)
            sub["x"] = Z[:,0]; sub["y"] = Z[:,1]
            other = sub[~sub[label_col].isin(label_top)]
            ax.scatter(other["x"], other["y"], s=4, c="#d8d8d8", alpha=0.45, linewidths=0)
            for lab in label_top:
                s = sub[sub[label_col] == lab]
                ax.scatter(s["x"], s["y"], s=12, c=label_palette[lab], alpha=0.85,
                           linewidths=0.25, edgecolors="white")
            ax.set_xticks([]); ax.set_yticks([])
            if fi == 0:
                ax.set_title(COND_TITLE[cond], fontsize=10.5, fontweight="semibold", pad=6)
            if ci == 0:
                ax.set_ylabel(fam, fontsize=10, fontweight="semibold", labelpad=8)
            print(f"  {fam}/{cond} done ({time.time()-t0:.0f}s)", flush=True)

    from matplotlib.lines import Line2D
    leg_handles = [Line2D([0],[0], marker="o", color="w", markerfacecolor=label_palette[lab],
                           markeredgecolor="white", markersize=8, label=label_short(lab))
                   for lab in label_top]
    leg_handles.append(Line2D([0],[0], marker="o", color="w", markerfacecolor="#d8d8d8",
                               markeredgecolor="white", markersize=8, label=legend_others))
    fig.legend(handles=leg_handles, loc="lower center", ncol=4, frameon=True, framealpha=0.95,
               edgecolor="#333", fontsize=9, bbox_to_anchor=(0.5, -0.012),
               columnspacing=1.2, handletextpad=0.4)
    plt.tight_layout(rect=[0, 0.025, 1, 1.0])
    plt.savefig(FIG_DIR / f"{fname}.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(SVG_DIR / f"{fname}.svg", bbox_inches="tight")
    plt.close()
    print(f"saved {fname}.pdf")

print("\n=== Grid 1: by trauma type ===")
make_grid("trauma", trauma_color, top_trauma, short,
          "trauma type",
          "trauma_stereotyping_tiers",
          "Trauma-type clusters by model capability tier (BGE per-cell $t$-SNE)",
          "22 other trauma types")

print("\n=== Grid 2: by cognitive signature ===")
make_grid("signature", sig_color, top_sig, lambda s: s,
          "cognitive signature",
          "signature_clustering_tiers",
          "Cognitive-signature clusters by model capability tier (BGE per-cell $t$-SNE)",
          "25 other signatures")
print(f"Total: {time.time()-t0:.0f}s")
