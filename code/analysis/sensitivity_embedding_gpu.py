"""Sensitivity analysis #1: encoder robustness for the cross-model convergence claim.

The body claim is that within-persona cross-model cosine similarity is highest
under full, monotonically decreasing through no-formulation to zero-shot
(MPNet, mu = 0.79 / 0.77 / 0.74; d = +1.41 for full-vs-zero-shot).

We re-embed the vignettes with a second encoder (BGE-base, different
architecture and training data than MPNet) and re-compute the same statistic,
to show the pattern is not encoder-specific.

Runs on CPU; estimated ~20-40 min on 16,500 short clinical texts.
"""
import os, glob, json, pathlib, sys
import numpy as np, pandas as pd
# Force unbuffered output (Windows + python on file)
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
print("Starting script...", flush=True)
from sentence_transformers import SentenceTransformer
from scipy.stats import ttest_rel
print("Imports done.", flush=True)

OUT_ROOT = pathlib.Path(r"data/output")
CONDS = ["full", "no_formulation", "zero_shot"]
# Match the 11 generation models from the body analysis (exclude gpt-oss-20b, llama3.1-70b, qwen2.5-72b which are in folder but not in the analysis set)
MODELS = ["claude-haiku-4-5","claude-sonnet-4-6","deepseek-chat","deepseek-reasoner",
          "gemini-2.5-flash","gemini-2.5-pro","gpt-4o-mini","gpt-5.4","gpt-5.4-mini",
          "qwen2.5-32b","qwen3.6-35b"]

# Load all vignettes into (cond, model, persona_id) -> text
print("Loading vignettes...")
records = []
for cond in CONDS:
    for mdl in MODELS:
        d = OUT_ROOT / cond / mdl
        if not d.exists():
            print(f"  missing dir: {d}")
            continue
        for jp in sorted(d.glob("experiment_*.json")):
            try:
                with open(jp, encoding="utf-8") as f:
                    obj = json.load(f)
                # The vignette text is in 'vignette' or 'final_vignette' or 'text' depending on schema; try common keys
                text = obj.get("final_vignette") or obj.get("vignette") or obj.get("text")
                pid = obj.get("persona_id") or int(jp.stem.split("_")[1])
                if text and text.strip():
                    records.append((cond, mdl, int(pid), text))
            except Exception as e:
                continue
print(f"Loaded {len(records)} vignettes")
df = pd.DataFrame(records, columns=["condition","model","persona_id","text"])
print(df.groupby(["condition"])["persona_id"].nunique())

# Embed
print("\nLoading BGE-base (GPU)...")
model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
print("Embedding (this will take a while on CPU)...")
embs = model.encode(df["text"].tolist(), batch_size=32, show_progress_bar=True,
                    normalize_embeddings=True, convert_to_numpy=True)
print(f"Embeddings shape: {embs.shape}")
df["emb_idx"] = range(len(df))

# Save embeddings for reuse
np.save("bge_gpu_embeddings.npy", embs)
df[["condition","model","persona_id","emb_idx"]].to_csv("bge_gpu_index.csv", index=False)
print("Saved bge_gpu_embeddings.npy + bge_gpu_index.csv")

# Compute within-persona cross-model mean cosine similarity per condition
def within_persona_mean_sim(sub_df, embs):
    """For one (condition, persona_id), compute mean pairwise cosine over the
    available model embeddings. Embeddings are already normalized so dot = cos."""
    idx = sub_df["emb_idx"].values
    if len(idx) < 2: return np.nan
    V = embs[idx]  # M x d
    sim = V @ V.T
    M = len(idx)
    # mean of off-diagonal upper triangle
    iu = np.triu_indices(M, k=1)
    return sim[iu].mean()

print("\nComputing within-persona cross-model similarity...")
per_persona = []
for cond in CONDS:
    sub = df[df["condition"] == cond]
    for pid, g in sub.groupby("persona_id"):
        s = within_persona_mean_sim(g, embs)
        per_persona.append((cond, pid, s, len(g)))
sp = pd.DataFrame(per_persona, columns=["condition","persona_id","mean_sim","n_models"])
sp.to_csv("bge_gpu_per_persona_sim.csv", index=False)

print("\n--- Per-condition mu (BGE) ---")
print(sp.groupby("condition")["mean_sim"].agg(["mean","std","count"]).to_string())

# Paired t-tests (pair on persona)
print("\n--- Paired t-tests (BGE) ---")
piv = sp.pivot_table(index="persona_id", columns="condition", values="mean_sim")
piv = piv.dropna()
for a, b in [("full","no_formulation"),("full","zero_shot"),("no_formulation","zero_shot")]:
    da, db = piv[a].values, piv[b].values
    diff = da - db
    t, p = ttest_rel(da, db)
    dz = diff.mean() / diff.std(ddof=1)
    print(f"{a:18s} vs {b:18s}: dmu = {diff.mean():+.4f}, t = {t:+.2f}, p = {p:.2e}, d_z = {dz:+.3f}")
