"""Length-controlled re-analysis of the formulation effect.

Reviewer concern: full vignettes are longer than zero-shot; the perceived-quality
and EC-coverage gradients track length. We need to show the formulation effect
is not reducible to "more tokens".

Three approaches:
1. Within-length-band comparison: stratify by token quartile within zero-shot,
   then compare scaled-judge ratings at matched length across conditions.
2. Length covariate regression: rating ~ condition + log(tokens), report condition
   coefficient after controlling.
3. Length-matched pairing: for each zero-shot vignette, find the nearest-length
   no-formulation and full vignette of the SAME persona, compare.
"""
import json, pathlib, sys
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None

OUT_ROOT = pathlib.Path(r"data/output")
JUDGE_ROOT = pathlib.Path(r"data/llm_judge")
CONDS = ["full", "no_formulation", "zero_shot"]
EXCLUDE = "gpt-4o-mini"

# Collect: vignette_id, persona_id, model, condition, n_tokens
print("Loading vignette metadata and judge ratings...")
rows = []
for cond in CONDS:
    cond_dir = OUT_ROOT / cond
    for model_dir in cond_dir.iterdir():
        if not model_dir.is_dir() or model_dir.name == EXCLUDE:
            continue
        model = model_dir.name
        # Load judge ratings
        judge_file = JUDGE_ROOT / cond / model / "llm_judge_deepseek-v4-flash.jsonl"
        ratings = {}
        if judge_file.exists():
            for line in open(judge_file, encoding="utf-8"):
                try:
                    j = json.loads(line)
                    if j.get("parse_error"):
                        continue
                    ratings[j["vignette_id"]] = j
                except Exception:
                    continue
        for jp in model_dir.glob("experiment_*.json"):
            try:
                d = json.load(open(jp, encoding="utf-8"))
                pid = str(d["persona_id"])
                vid = f"{cond}_{model}_{pid}"  # match judge file format
                tokens = d.get("token_usage", {}).get("total_tokens") or d.get("vignette_word_count")
                if tokens is None:
                    tokens = len(d.get("vignette", "").split())
                rating = ratings.get(vid, {})
                row = {
                    "vignette_id": vid,
                    "persona_id": pid,
                    "model": model,
                    "condition": cond,
                    "tokens": int(tokens) if tokens else 0,
                    "word_count": int(d.get("vignette_word_count", 0)),
                    "clarity": rating.get("clarity"),
                    "relevance": rating.get("relevance"),
                    "importance": rating.get("importance"),
                    "g1_grounded": rating.get("g1_grounded"),
                    "g2_narrative": rating.get("g2_narrative"),
                    "g3_explicit": rating.get("g3_explicit"),
                    "g4_relevant": rating.get("g4_relevant"),
                    "ec_threat": rating.get("ec_threat"),
                    "ec_appraisals": rating.get("ec_appraisals"),
                    "ec_memory": rating.get("ec_memory"),
                    "ec_strategies": rating.get("ec_strategies"),
                    "ec_triggers": rating.get("ec_triggers"),
                }
                rows.append(row)
            except Exception as e:
                continue
df = pd.DataFrame(rows)
print(f"Loaded {len(df)} vignettes across {df['condition'].nunique()} conditions, {df['model'].nunique()} models.")
print(df.groupby("condition")["word_count"].agg(["mean", "median", "std"]).round(0).to_string())
print()

# Use word count (more stable than token usage which includes prompt)
LEN_COL = "word_count"
ORDINAL_ITEMS = ["clarity", "relevance", "importance", "g1_grounded", "g2_narrative", "g3_explicit", "g4_relevant"]
EC_ITEMS = ["ec_threat", "ec_appraisals", "ec_memory", "ec_strategies", "ec_triggers"]

# ============================================================
# ANALYSIS 1: Within-length-band comparison
# Use length deciles from ZERO-SHOT distribution as anchor bands.
# For each band, compute mean rating in each condition restricted to vignettes
# whose length falls in that band.
# ============================================================
print("="*70)
print("ANALYSIS 1: Within-length-band comparison")
print("="*70)
# Define bands from full distribution (10 deciles)
edges = np.percentile(df[LEN_COL], np.linspace(0, 100, 11))
df["len_band"] = pd.cut(df[LEN_COL], bins=edges, labels=range(10), include_lowest=True)
print("\nLength bands (word count edges):")
for i in range(10):
    n_per = df[df["len_band"] == i].groupby("condition").size()
    print(f"  band {i}: [{edges[i]:.0f}, {edges[i+1]:.0f}]  n={n_per.to_dict()}")

print("\nMean ratings by band x condition (subset of items):")
for item in ["importance", "g2_narrative"]:
    print(f"\n  {item}:")
    pivot = df.groupby(["len_band", "condition"])[item].mean().unstack()
    print(pivot.round(3).to_string())

# Find overlap region — bands where all three conditions have >= 50 vignettes
overlap_bands = []
for i in range(10):
    n_per = df[df["len_band"] == i].groupby("condition").size()
    if all(n_per.get(c, 0) >= 50 for c in CONDS):
        overlap_bands.append(i)
print(f"\nLength bands with >=50 vignettes in all three conditions: {overlap_bands}")

# Within these "overlap" bands, compute mean ratings per condition
print("\n=== OVERLAP-BAND COMPARISON (length-matched) ===")
overlap = df[df["len_band"].isin(overlap_bands)]
print(f"Overlap n: {len(overlap)} ({overlap.groupby('condition').size().to_dict()})")

for item in ORDINAL_ITEMS + EC_ITEMS:
    means = overlap.groupby("condition")[item].mean()
    if all(c in means.index for c in CONDS):
        f, n, z = means["full"], means["no_formulation"], means["zero_shot"]
        print(f"  {item:14s}: F={f:.3f}, NF={n:.3f}, Z={z:.3f}  F-Z={f-z:+.3f}")

# ============================================================
# ANALYSIS 2: OLS regression with length covariate
# ============================================================
print()
print("="*70)
print("ANALYSIS 2: OLS with length covariate")
print("="*70)
import statsmodels.formula.api as smf
df["log_words"] = np.log(df[LEN_COL].clip(lower=1))
df["cond_full"] = (df["condition"] == "full").astype(int)
df["cond_nf"]   = (df["condition"] == "no_formulation").astype(int)
# zero_shot is reference
for item in ["importance", "g2_narrative", "ec_strategies", "ec_appraisals", "ec_threat", "ec_memory", "ec_triggers", "clarity"]:
    sub = df[df[item].notna()].copy()
    if len(sub) < 100:
        continue
    # Model 1: rating ~ condition only
    m1 = smf.ols(f"{item} ~ cond_full + cond_nf", data=sub).fit()
    # Model 2: rating ~ condition + log_words
    m2 = smf.ols(f"{item} ~ cond_full + cond_nf + log_words", data=sub).fit()
    print(f"\n  {item}:")
    print(f"    No length:  full coef = {m1.params['cond_full']:+.3f}  (t={m1.tvalues['cond_full']:.1f})")
    print(f"    With log(words): full coef = {m2.params['cond_full']:+.3f}  (t={m2.tvalues['cond_full']:.1f})  log_words coef = {m2.params['log_words']:+.3f}")
    print(f"    Reduction in 'full' effect when controlling for length: {(1 - m2.params['cond_full']/m1.params['cond_full'])*100:+.1f}%")

# ============================================================
# ANALYSIS 3: Length-matched pairing within persona
# ============================================================
print()
print("="*70)
print("ANALYSIS 3: Length-matched pairing within persona")
print("Each persona has 30 vignettes (10 models x 3 conditions).")
print("For each persona, find the (full, zero-shot) pair with smallest length difference.")
print("="*70)
match_rows = []
for pid, g in df.groupby("persona_id"):
    full = g[g.condition == "full"][[LEN_COL, "model"] + ORDINAL_ITEMS + EC_ITEMS]
    zs   = g[g.condition == "zero_shot"][[LEN_COL, "model"] + ORDINAL_ITEMS + EC_ITEMS]
    if len(full) == 0 or len(zs) == 0:
        continue
    # for each zs vignette, find the closest-length full vignette
    for _, zrow in zs.iterrows():
        best = (full[LEN_COL] - zrow[LEN_COL]).abs().idxmin()
        frow = full.loc[best]
        if abs(frow[LEN_COL] - zrow[LEN_COL]) > 200:
            continue  # skip if no close match
        rec = {"persona_id": pid, "len_z": zrow[LEN_COL], "len_f": frow[LEN_COL], "len_diff": abs(frow[LEN_COL] - zrow[LEN_COL])}
        for item in ORDINAL_ITEMS + EC_ITEMS:
            rec[f"{item}_z"] = zrow[item]
            rec[f"{item}_f"] = frow[item]
        match_rows.append(rec)

mdf = pd.DataFrame(match_rows)
print(f"\nMatched pairs: {len(mdf)} (median len_diff = {mdf['len_diff'].median():.0f} words)")
print(f"Mean lengths in matched pairs: full {mdf['len_f'].mean():.0f}, zs {mdf['len_z'].mean():.0f}")
for item in ["importance", "g2_narrative", "ec_strategies", "ec_appraisals", "ec_threat", "ec_memory"]:
    diffs = mdf[f"{item}_f"] - mdf[f"{item}_z"]
    diffs = diffs.dropna()
    if len(diffs) < 50:
        continue
    dz = diffs.mean() / diffs.std(ddof=1)
    from scipy.stats import ttest_1samp
    t, p = ttest_1samp(diffs, 0)
    print(f"  {item:14s}: n={len(diffs):4}  mean(F-Z) = {diffs.mean():+.3f}  d_z = {dz:+.3f}  t={t:+.2f}  p={p:.2e}")
