"""Regenerate cross-model convergence analyses with gpt-4o-mini excluded.

Outputs:
  - per_persona_sim_mpnet_10m.csv, per_persona_sim_bge_10m.csv (per-persona stats)
  - cluster_gap_results_10m.csv
  - figures: persona_identity_distributions.pdf, sens_embedding.pdf, sens_clustering.pdf
  - prints all numbers needed to update the manuscript.
"""
import numpy as np, pandas as pd, pathlib, json
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
import matplotlib as mpl

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")
SVG_DIR.mkdir(parents=True, exist_ok=True)
ANA = pathlib.Path(r"data/analysis")

mpl.rcParams.update({
    "font.family": "DejaVu Sans","font.size": 10,
    "axes.titlesize": 11,"axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True,"grid.alpha": 0.25,"grid.linewidth": 0.5,
})

COND_LBL = {"full":"Full","no_formulation":"No-form.","zero_shot":"Zero-shot"}
COND_COLOR = {"full":"#2E5C8A","no_formulation":"#E08E45","zero_shot":"#A03830"}
CONDS = ["full","no_formulation","zero_shot"]
EXCLUDE = "gpt-4o-mini"

# ============================================================
# Load embeddings
# ============================================================
print("Loading embeddings...")
E_mpnet = np.load(ANA / "embeddings_mpnet.npy")
idx_mpnet = pd.read_parquet(ANA / "all_vignettes.parquet").reset_index(drop=True)
idx_mpnet["emb_idx"] = idx_mpnet.index
E_mpnet = E_mpnet / np.maximum(np.linalg.norm(E_mpnet, axis=1, keepdims=True), 1e-9)

E_bge = np.load("bge_gpu_embeddings.npy")
idx_bge = pd.read_csv("bge_gpu_index.csv")
E_bge = E_bge / np.maximum(np.linalg.norm(E_bge, axis=1, keepdims=True), 1e-9)

# Filter to 10 models
keep_mpnet = idx_mpnet[idx_mpnet["model"] != EXCLUDE].copy()
keep_bge   = idx_bge[idx_bge["model"] != EXCLUDE].copy()
print(f"MPNet rows: {len(idx_mpnet)} -> {len(keep_mpnet)}")
print(f"BGE   rows: {len(idx_bge)} -> {len(keep_bge)}")


# ============================================================
# Per-persona cross-model mean cosine similarity
# ============================================================
def within_persona_mean_sim(sub, E):
    idx = sub["emb_idx"].values
    if len(idx) < 2:
        return np.nan
    V = E[idx]
    sim = V @ V.T
    iu = np.triu_indices(len(idx), k=1)
    return sim[iu].mean()


def compute_per_persona(idx_df, E):
    out = []
    for cond in CONDS:
        sub = idx_df[idx_df["condition"] == cond]
        for pid, g in sub.groupby("persona_id"):
            s = within_persona_mean_sim(g, E)
            out.append((cond, pid, s, len(g)))
    return pd.DataFrame(out, columns=["condition","persona_id","mean_sim","n_models"])


mpnet_pp = compute_per_persona(keep_mpnet, E_mpnet)
bge_pp   = compute_per_persona(keep_bge, E_bge)
mpnet_pp.to_csv("per_persona_sim_mpnet_10m.csv", index=False)
bge_pp.to_csv("per_persona_sim_bge_10m.csv", index=False)

print("\n=== MPNet 10-model per-condition mu ===")
print(mpnet_pp.groupby("condition")["mean_sim"].agg(["mean","std","count"]).to_string())
print("\n=== BGE 10-model per-condition mu ===")
print(bge_pp.groupby("condition")["mean_sim"].agg(["mean","std","count"]).to_string())

def paired_stats(df):
    piv = df.pivot_table(index="persona_id", columns="condition", values="mean_sim").dropna()
    out = {}
    for a, b in [("full","no_formulation"),("full","zero_shot"),("no_formulation","zero_shot")]:
        diff = piv[a].values - piv[b].values
        t, p = ttest_rel(piv[a].values, piv[b].values)
        dz = diff.mean() / diff.std(ddof=1)
        out[f"{a}_vs_{b}"] = dict(dmu=float(diff.mean()), t=float(t), p=float(p), dz=float(dz))
    return out

print("\n=== MPNet 10-model paired contrasts ===")
mp_stats = paired_stats(mpnet_pp)
for k, v in mp_stats.items():
    print(f"  {k:35s}: dmu={v['dmu']:+.4f}, t={v['t']:+.2f}, p={v['p']:.2e}, d_z={v['dz']:+.3f}")
print("\n=== BGE 10-model paired contrasts ===")
bge_stats = paired_stats(bge_pp)
for k, v in bge_stats.items():
    print(f"  {k:35s}: dmu={v['dmu']:+.4f}, t={v['t']:+.2f}, p={v['p']:.2e}, d_z={v['dz']:+.3f}")


# ============================================================
# Figure 1: persona_identity_distributions.pdf (MPNet body figure)
# ============================================================
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for cond in CONDS:
    s = mpnet_pp[mpnet_pp["condition"] == cond]["mean_sim"]
    ax.hist(s, bins=30, alpha=0.55, color=COND_COLOR[cond],
            label=f"{COND_LBL[cond]} ($\\mu$={s.mean():.3f})",
            edgecolor="white", linewidth=0.4)
ax.set_xlabel("Within-persona cross-model mean cosine similarity (MPNet)")
ax.set_ylabel("Number of personas")
ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "persona_identity_distributions.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "persona_identity_distributions.svg", bbox_inches="tight")
plt.close()
print("\nSaved persona_identity_distributions.pdf")


# ============================================================
# Figure 2: sens_embedding.pdf (appendix MPNet vs BGE)
# ============================================================
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))

# Panel (a): BGE distribution
for cond in CONDS:
    s = bge_pp[bge_pp["condition"] == cond]["mean_sim"]
    ax[0].hist(s, bins=30, alpha=0.55, color=COND_COLOR[cond],
               label=f"{COND_LBL[cond]} ($\\mu$={s.mean():.3f})",
               edgecolor="white", linewidth=0.4)
ax[0].set_xlabel("Within-persona cross-model mean cosine similarity (BGE)")
ax[0].set_ylabel("Number of personas")
ax[0].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
ax[0].set_title("(a) BGE per-persona similarity distribution", loc="left", fontweight="semibold")

# Panel (b): MPNet vs BGE d_z
contrasts = ["Full vs Zero-shot", "Full vs No-form.", "No-form. vs Zero-shot"]
mpnet_dz = [mp_stats["full_vs_zero_shot"]["dz"], mp_stats["full_vs_no_formulation"]["dz"], mp_stats["no_formulation_vs_zero_shot"]["dz"]]
bge_dz   = [bge_stats["full_vs_zero_shot"]["dz"], bge_stats["full_vs_no_formulation"]["dz"], bge_stats["no_formulation_vs_zero_shot"]["dz"]]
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
ax[1].set_xticks(x); ax[1].set_xticklabels(contrasts, fontsize=8.5, rotation=10, ha="right")
ax[1].set_ylabel("Paired Cohen's $d_z$ (persona-level)")
ax[1].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)
ax[1].set_title("(b) Effect-size replication across encoders", loc="left", fontweight="semibold")
ax[1].set_ylim(0, 2.0)
ax[1].axhline(0.8, color="#888", linestyle=(0,(4,4)), linewidth=0.6, alpha=0.6)
ax[1].text(2.4, 0.82, "large effect", fontsize=7.5, color="#666", style="italic", ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "sens_embedding.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "sens_embedding.svg", bbox_inches="tight")
plt.close()
print("Saved sens_embedding.pdf")


# ============================================================
# Figure 3: sens_clustering.pdf (BGE cluster cohesion, 10-model filter)
# ============================================================
personas_cache = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")[["trauma_type"]]

def sig(pid):
    return "+".join(sorted([n[:4] for n in personas_cache.get(str(pid), {}).get("active_nodes", [])]))

keep_bge["signature"] = keep_bge["persona_id"].apply(sig)
keep_bge["trauma"]    = keep_bge["persona_id"].map(demo_unique["trauma_type"])

def gap(sub, label_col, n_boot=20, seed=0):
    rng = np.random.default_rng(seed)
    n_sample = min(2000, len(sub))
    gaps = []
    for b in range(n_boot):
        s = sub.sample(n_sample, random_state=seed+b)
        X = E_bge[s["emb_idx"].values]
        y = np.array(s[label_col].astype(str).values)
        S = X @ X.T
        np.fill_diagonal(S, np.nan)
        n = len(y)
        same = (y[:, None] == y[None, :])
        diag = np.eye(n, dtype=bool)
        within  = np.nanmean(S[same & ~diag])
        between = np.nanmean(S[~same & ~diag])
        gaps.append(within - between)
    return float(np.mean(gaps)), float(np.std(gaps))

print("\n=== Cluster gap (BGE, 10 models) ===")
results = []
for cond in CONDS:
    sub = keep_bge[keep_bge["condition"] == cond]
    g_tr, s_tr   = gap(sub, "trauma")
    g_sig, s_sig = gap(sub, "signature")
    ratio = g_sig / g_tr if g_tr != 0 else float("nan")
    print(f"  {cond:18s}: trauma={g_tr:.4f}±{s_tr:.4f}  sig={g_sig:.4f}±{s_sig:.4f}  ratio={ratio:.3f}")
    results.append({"condition":cond,"gap_trauma":g_tr,"std_trauma":s_tr,
                    "gap_sig":g_sig,"std_sig":s_sig,"ratio":ratio})
rdf = pd.DataFrame(results)
rdf.to_csv("cluster_gap_results_10m.csv", index=False)

# Two-panel cluster figure
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
x = np.arange(len(CONDS)); width = 0.35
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
print("Saved sens_clustering.pdf")

print("\n" + "="*70)
print("SUMMARY for TeX update:")
print("="*70)
print(f"\nMPNet 10-model:")
print(f"  full mu     = {mpnet_pp[mpnet_pp.condition=='full']['mean_sim'].mean():.3f}")
print(f"  no-form mu  = {mpnet_pp[mpnet_pp.condition=='no_formulation']['mean_sim'].mean():.3f}")
print(f"  zero-shot mu= {mpnet_pp[mpnet_pp.condition=='zero_shot']['mean_sim'].mean():.3f}")
print(f"  d_z F-Z  = {mp_stats['full_vs_zero_shot']['dz']:+.3f}")
print(f"  d_z F-NF = {mp_stats['full_vs_no_formulation']['dz']:+.3f}")
print(f"  d_z NF-Z = {mp_stats['no_formulation_vs_zero_shot']['dz']:+.3f}")
print(f"\nBGE 10-model:")
print(f"  full mu     = {bge_pp[bge_pp.condition=='full']['mean_sim'].mean():.3f}")
print(f"  no-form mu  = {bge_pp[bge_pp.condition=='no_formulation']['mean_sim'].mean():.3f}")
print(f"  zero-shot mu= {bge_pp[bge_pp.condition=='zero_shot']['mean_sim'].mean():.3f}")
print(f"  d_z F-Z  = {bge_stats['full_vs_zero_shot']['dz']:+.3f}")
print(f"  d_z F-NF = {bge_stats['full_vs_no_formulation']['dz']:+.3f}")
print(f"  d_z NF-Z = {bge_stats['no_formulation_vs_zero_shot']['dz']:+.3f}")
print(f"\nCluster gap (BGE, 10 models):")
for r in results:
    print(f"  {r['condition']:18s}: trauma={r['gap_trauma']:.4f} sig={r['gap_sig']:.4f} ratio={r['ratio']:.3f}")
