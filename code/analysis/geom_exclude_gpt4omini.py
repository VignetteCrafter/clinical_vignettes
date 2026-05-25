"""Re-run cross-model convergence under MPNet and BGE, with and without gpt-4o-mini.

Reports per-condition mu, paired d_z, t-stat, p, and number of pairs per persona.
"""
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
import pathlib

ANA = pathlib.Path(r"data/analysis")

# Load MPNet
E_mpnet = np.load(ANA / "embeddings_mpnet.npy")
idx_mpnet = pd.read_parquet(ANA / "all_vignettes.parquet").reset_index(drop=True)
idx_mpnet["emb_idx"] = idx_mpnet.index
n_mpnet = np.linalg.norm(E_mpnet, axis=1, keepdims=True)
E_mpnet = E_mpnet / np.where(n_mpnet > 0, n_mpnet, 1.0)

# Load BGE
E_bge = np.load("bge_gpu_embeddings.npy")
idx_bge = pd.read_csv("bge_gpu_index.csv")
# BGE already normalised? sanity-check + renorm
n_bge = np.linalg.norm(E_bge, axis=1, keepdims=True)
E_bge = E_bge / np.where(n_bge > 0, n_bge, 1.0)

print("Loaded.")
print("MPNet:", E_mpnet.shape, "index rows:", len(idx_mpnet))
print("BGE:  ", E_bge.shape, "index rows:", len(idx_bge))
print("Models in MPNet idx:", sorted(idx_mpnet["model"].unique()))
print("Conditions in MPNet idx:", sorted(idx_mpnet["condition"].unique()))

CONDS = ["full", "no_formulation", "zero_shot"]


def within_persona_mean_sim(sub, E):
    idx = sub["emb_idx"].values
    if len(idx) < 2:
        return np.nan
    V = E[idx]
    sim = V @ V.T
    iu = np.triu_indices(len(idx), k=1)
    return sim[iu].mean()


def compute(name, E, idx_df, models):
    print(f"\n=== {name}: {len(models)} models ===")
    sub_idx = idx_df[idx_df["model"].isin(models)].copy()
    per_persona = []
    for cond in CONDS:
        sub = sub_idx[sub_idx["condition"] == cond]
        for pid, g in sub.groupby("persona_id"):
            s = within_persona_mean_sim(g, E)
            per_persona.append((cond, pid, s, len(g)))
    sp = pd.DataFrame(per_persona, columns=["condition", "persona_id", "mean_sim", "n_models"])
    print("Per-condition mu:")
    print(sp.groupby("condition")["mean_sim"].agg(["mean", "std", "count"]).to_string())
    print(f"n_models actually used per (cond,persona): {sp['n_models'].describe()[['min','mean','max']].to_dict()}")

    piv = sp.pivot_table(index="persona_id", columns="condition", values="mean_sim").dropna()
    print(f"Persona-paired n: {len(piv)}")
    print("Paired contrasts:")
    for a, b in [("full", "no_formulation"), ("full", "zero_shot"), ("no_formulation", "zero_shot")]:
        diff = piv[a].values - piv[b].values
        t, p = ttest_rel(piv[a].values, piv[b].values)
        dz = diff.mean() / diff.std(ddof=1)
        print(f"  {a:>18s} - {b:18s}: dmu = {diff.mean():+.4f}, t = {t:+.2f}, p = {p:.2e}, d_z = {dz:+.3f}")


ALL_MODELS = sorted(set(idx_mpnet["model"].unique()) & set(idx_bge["model"].unique()))
print("\nCommon models:", ALL_MODELS)
EXCL_4OMINI = [m for m in ALL_MODELS if m != "gpt-4o-mini"]

compute("MPNet, 11 models (current body)", E_mpnet, idx_mpnet, ALL_MODELS)
compute("MPNet, 10 models (excl. gpt-4o-mini)", E_mpnet, idx_mpnet, EXCL_4OMINI)
compute("BGE, 11 models (current sensitivity)", E_bge, idx_bge, ALL_MODELS)
compute("BGE, 10 models (excl. gpt-4o-mini)", E_bge, idx_bge, EXCL_4OMINI)
