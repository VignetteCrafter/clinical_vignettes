"""Cluster-quality visualization across conditions: trauma vs formulation."""
import numpy as np, pandas as pd, json, pathlib
import matplotlib.pyplot as plt
import matplotlib as mpl

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
    "axes.titlesize":11,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

E = np.load("bge_gpu_embeddings.npy")
idx = pd.read_csv("bge_gpu_index.csv")
personas = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")[["trauma_type"]]

def sig(pid):
    return "+".join(sorted([n[:4] for n in personas.get(str(pid),{}).get("active_nodes",[])]))
idx["signature"] = idx["persona_id"].apply(sig)
idx["trauma"] = idx["persona_id"].map(demo_unique["trauma_type"])

# Compute within-between gap for each (condition, label) via bootstrap
def gap(sub, label_col, n_boot=20, seed=0):
    rng = np.random.default_rng(seed)
    n_sample = min(2000, len(sub))
    gaps = []
    for b in range(n_boot):
        s = sub.sample(n_sample, random_state=seed+b)
        X = E[s["emb_idx"].values]
        y = np.array(s[label_col].astype(str).values)
        S = X @ X.T
        np.fill_diagonal(S, np.nan)
        n = len(y)
        same = (y[:, None] == y[None, :])
        diag = np.eye(n, dtype=bool)
        within = np.nanmean(S[same & ~diag])
        between = np.nanmean(S[~same & ~diag])
        gaps.append(within - between)
    return np.mean(gaps), np.std(gaps)

CONDS = ["full","no_formulation","zero_shot"]
COND_LBL = {"full":"Full","no_formulation":"No-form.","zero_shot":"Zero-shot"}
COND_COLOR = {"full":"#2E5C8A","no_formulation":"#E08E45","zero_shot":"#A03830"}

results = []
print("Computing bootstrapped gaps...")
for cond in CONDS:
    sub = idx[idx["condition"]==cond]
    g_tr, s_tr = gap(sub, "trauma")
    g_sig, s_sig = gap(sub, "signature")
    results.append({"condition":cond, "gap_trauma":g_tr, "std_trauma":s_tr,
                    "gap_sig":g_sig, "std_sig":s_sig, "ratio":g_sig/g_tr})
    print(f"  {cond}: trauma={g_tr:.4f}+-{s_tr:.4f}, sig={g_sig:.4f}+-{s_sig:.4f}, ratio={g_sig/g_tr:.3f}")
rdf = pd.DataFrame(results)
rdf.to_csv("cluster_gap_results.csv", index=False)

# Two-panel figure
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
x = np.arange(len(CONDS))
width = 0.35

# Panel a: side-by-side bars trauma vs formulation
b1 = ax[0].bar(x - width/2, rdf["gap_trauma"], width, yerr=rdf["std_trauma"],
               label="By trauma type ($n_g{=}29$)", color="#7A7AA0",
               edgecolor="white", linewidth=0.5,
               error_kw={"ecolor":"#333","linewidth":1.0,"capsize":2.5})
b2 = ax[0].bar(x + width/2, rdf["gap_sig"], width, yerr=rdf["std_sig"],
               label="By cognitive signature ($n_g{=}32$)", color="#2E5C8A",
               edgecolor="white", linewidth=0.5,
               error_kw={"ecolor":"#333","linewidth":1.0,"capsize":2.5})
ax[0].set_xticks(x); ax[0].set_xticklabels([COND_LBL[c] for c in CONDS], fontsize=10)
ax[0].set_ylabel("Within$-$between cosine gap")
ax[0].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=8.5)
ax[0].set_title("(a) Cluster cohesion by label type", loc="left", fontweight="semibold")
ax[0].set_ylim(0, 0.04)

# Panel b: the ratio
bars3 = ax[1].bar(x, rdf["ratio"], width=0.55,
                   color=[COND_COLOR[c] for c in CONDS],
                   edgecolor="white", linewidth=0.5)
ax[1].set_xticks(x); ax[1].set_xticklabels([COND_LBL[c] for c in CONDS], fontsize=10)
ax[1].set_ylabel("Formulation-gap $/$ Trauma-gap")
ax[1].set_title("(b) Formulation-vs-trauma cluster ratio", loc="left", fontweight="semibold")
ax[1].axhline(1.0, color="#888", linestyle=(0,(4,4)), linewidth=0.6, alpha=0.6)
for bar, val in zip(bars3, rdf["ratio"]):
    ax[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015,
               f"{val:.2f}", ha="center", fontsize=9.5, fontweight="bold", color="#222")
ax[1].set_ylim(0, 0.6)

plt.tight_layout()
plt.savefig(FIG_DIR / "sens_clustering.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_clustering.svg", bbox_inches="tight")
plt.close()
print("\nsaved sens_clustering.pdf + .svg")
print(rdf.to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x,float) else str(x)))
