"""Clustering quality of vignette embeddings by:
   (a) trauma type, (b) active_nodes signature.
For each condition we compute silhouette and within-vs-between similarity.
If the formulation prompts personas with their cognitive signature, we expect
full-condition vignettes to cluster more tightly by signature than no-form or
zero-shot. Conversely, if zero-shot reverts to trauma-type templates, we expect
zero-shot to cluster more tightly by trauma_type than by signature."""
import numpy as np, pandas as pd, json, time
from sklearn.metrics import silhouette_score
from collections import Counter

t0 = time.time()
print("Loading data...", flush=True)
E = np.load("bge_gpu_embeddings.npy")
idx = pd.read_csv("bge_gpu_index.csv")
personas = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
# Persona demographic info
demo = pd.read_csv(r"data/analysis/personas_long.csv")
demo_unique = demo.drop_duplicates("persona_id").set_index("persona_id")[["trauma_type"]]
print(f"  E: {E.shape}, idx: {len(idx)}, n_personas: {len(personas)}")

# Build per-vignette labels
def sig_label(pid):
    nodes = personas.get(str(pid), {}).get("active_nodes", [])
    return "+".join(sorted([n[:4] for n in nodes]))

idx["signature"] = idx["persona_id"].apply(sig_label)
idx["trauma"] = idx["persona_id"].map(demo_unique["trauma_type"])

print(f"  n unique signatures: {idx['signature'].nunique()}")
print(f"  n unique trauma types: {idx['trauma'].nunique()}")

# Silhouette computation: heavy O(n^2) — restrict to subsample per condition
def silhouette_by_label(sub, label_col, n_sample=2000, seed=0):
    rng = np.random.default_rng(seed)
    if len(sub) > n_sample:
        s = sub.sample(n_sample, random_state=seed)
    else:
        s = sub
    X = E[s["emb_idx"].values]
    y = s[label_col].values
    # need labels with >= 2 samples in the sample
    counts = pd.Series(y).value_counts()
    valid = counts[counts >= 2].index
    mask = pd.Series(y).isin(valid).values
    if mask.sum() < 100 or pd.Series(y[mask]).nunique() < 2:
        return float("nan")
    return silhouette_score(X[mask], y[mask], metric="cosine")

# Within vs between similarity (full embeddings, no subsampling)
def within_between(sub, label_col):
    X = E[sub["emb_idx"].values]
    y = np.array(sub[label_col].astype(str).values)
    S = X @ X.T
    np.fill_diagonal(S, np.nan)
    n = len(y)
    same = (y[:, None] == y[None, :])
    diag = np.eye(n, dtype=bool)
    within = np.nanmean(S[same & ~diag])
    between = np.nanmean(S[~same & ~diag])
    return float(within), float(between), float(within - between)

print("\n=== Silhouette by trauma type (subsample 2000) ===")
print(f"{'condition':<18}{'silhouette':>12}{'within':>10}{'between':>10}{'gap':>10}")
for cond in ["full","no_formulation","zero_shot"]:
    sub = idx[idx["condition"] == cond]
    sil = silhouette_by_label(sub, "trauma")
    w, b, g = within_between(sub.sample(2000, random_state=0) if len(sub) > 2000 else sub, "trauma")
    print(f"{cond:<18}{sil:>12.4f}{w:>10.4f}{b:>10.4f}{g:>10.4f}")

print("\n=== Silhouette by active_nodes signature (subsample 2000) ===")
print(f"{'condition':<18}{'silhouette':>12}{'within':>10}{'between':>10}{'gap':>10}")
for cond in ["full","no_formulation","zero_shot"]:
    sub = idx[idx["condition"] == cond]
    sil = silhouette_by_label(sub, "signature")
    w, b, g = within_between(sub.sample(2000, random_state=0) if len(sub) > 2000 else sub, "signature")
    print(f"{cond:<18}{sil:>12.4f}{w:>10.4f}{b:>10.4f}{g:>10.4f}")

print(f"\nDone in {time.time()-t0:.1f}s.")
