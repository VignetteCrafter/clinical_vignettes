"""Length-robustness analysis for the appendix.

Generates:
- length_robustness.pdf (3-panel figure):
  (a) Vignette word-count distribution per condition
  (b) Per-model word counts, F vs Z (close to identity line for most models)
  (c) Formulation effect (d_z, full vs zero-shot) on EC items at matched length
- Numbers printed for the appendix table.
"""
import json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import ttest_1samp
import statsmodels.formula.api as smf

sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path(r"figures_svg")
OUT = pathlib.Path(r"data/output")
JUDGE = pathlib.Path(r"data/llm_judge")

EXCLUDE = "gpt-4o-mini"
CONDS = ["full", "no_formulation", "zero_shot"]
COND_LBL = {"full":"Full","no_formulation":"No-form.","zero_shot":"Zero-shot"}
COND_COLOR = {"full":"#2E5C8A","no_formulation":"#E08E45","zero_shot":"#A03830"}

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.titlesize":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

print("Loading vignettes + judge ratings...")
rows = []
MODELS_KEEP = {"claude-haiku-4-5","claude-sonnet-4-6","deepseek-chat","deepseek-reasoner",
               "gemini-2.5-flash","gemini-2.5-pro","gpt-5.4","gpt-5.4-mini",
               "qwen2.5-32b","qwen3.6-35b"}
for cond in CONDS:
    for model_dir in (OUT / cond).iterdir():
        m = model_dir.name
        if m not in MODELS_KEEP: continue
        judge_file = JUDGE / cond / m / "llm_judge_deepseek-v4-flash.jsonl"
        ratings = {}
        if judge_file.exists():
            for line in open(judge_file, encoding="utf-8"):
                try:
                    j = json.loads(line)
                    if j.get("parse_error"): continue
                    ratings[j["vignette_id"]] = j
                except: pass
        for jp in model_dir.glob("experiment_*.json"):
            try:
                d = json.load(open(jp, encoding="utf-8"))
                pid = str(d["persona_id"])
                vid = f"{cond}_{m}_{pid}"
                wc = d.get("vignette_word_count") or len(d.get("vignette","").split())
                r = ratings.get(vid, {})
                rows.append(dict(persona_id=pid, model=m, condition=cond, word_count=int(wc),
                                 clarity=r.get("clarity"), relevance=r.get("relevance"),
                                 importance=r.get("importance"),
                                 g2_narrative=r.get("g2_narrative"),
                                 ec_threat=r.get("ec_threat"), ec_appraisals=r.get("ec_appraisals"),
                                 ec_memory=r.get("ec_memory"), ec_strategies=r.get("ec_strategies"),
                                 ec_triggers=r.get("ec_triggers")))
            except: pass
df = pd.DataFrame(rows)
print(f"n={len(df)}, models={sorted(df['model'].unique())}")
print(df.groupby("condition")["word_count"].agg(["mean","std","count"]).round(1).to_string())

# ============================================================
# Per-model means and ratios
# ============================================================
pivot = df.pivot_table(index="model", columns="condition", values="word_count", aggfunc="mean").round(0)
pivot["F/Z"] = (pivot["full"] / pivot["zero_shot"]).round(2)
pivot["NF/Z"] = (pivot["no_formulation"] / pivot["zero_shot"]).round(2)
print()
print("PER-MODEL VIGNETTE WORD COUNTS:")
print(pivot.to_string())

# ============================================================
# 3-panel figure
# ============================================================
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))

# Panel (a): per-condition word-count distribution
for cond in CONDS:
    s = df[df.condition == cond]["word_count"]
    ax[0].hist(s, bins=np.arange(200, 1400, 40), alpha=0.55, color=COND_COLOR[cond],
               label=f"{COND_LBL[cond]} ($\\mu={s.mean():.0f}$)",
               edgecolor="white", linewidth=0.4)
ax[0].set_xlabel("Vignette word count")
ax[0].set_ylabel("Number of vignettes")
ax[0].set_title("(a) Vignette word count by condition", loc="left", fontweight="semibold")
ax[0].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=8.5)

# Panel (b): per-model F vs Z scatter
models_sorted = sorted(MODELS_KEEP)
fz_vals = pivot.loc[models_sorted, ["full","zero_shot"]].values
ax[1].plot([400,1000],[400,1000], "--", color="#888", linewidth=0.8, label="$y=x$ (identical length)")
ax[1].scatter(fz_vals[:,1], fz_vals[:,0], s=70, color="#2E5C8A", edgecolor="white", linewidth=0.7, zorder=3)
for m, (f, z) in zip(models_sorted, zip(fz_vals[:,0], fz_vals[:,1])):
    ax[1].annotate(m.replace("-","-\n",1), (z, f), fontsize=7, color="#333", xytext=(4,2),
                   textcoords="offset points")
ax[1].set_xlabel("Zero-shot mean word count")
ax[1].set_ylabel("Full mean word count")
ax[1].set_xlim(400, 1000); ax[1].set_ylim(400, 1000); ax[1].set_aspect("equal")
ax[1].set_title("(b) Per-model lengths cluster on $y=x$", loc="left", fontweight="semibold")
ax[1].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=8.5)

# Panel (c): length-matched within-persona effect sizes (d_z) for key items
# build matched pairs
match_rows = []
items = ["clarity","relevance","importance","g2_narrative","ec_strategies","ec_appraisals","ec_memory","ec_threat","ec_triggers"]
for pid, g in df.groupby("persona_id"):
    full = g[g.condition=="full"]
    zs   = g[g.condition=="zero_shot"]
    if len(full)==0 or len(zs)==0: continue
    for _, zr in zs.iterrows():
        idx = (full["word_count"] - zr["word_count"]).abs().idxmin()
        fr = full.loc[idx]
        if abs(fr["word_count"] - zr["word_count"]) > 100: continue
        rec = {"len_diff":abs(fr["word_count"]-zr["word_count"])}
        for it in items:
            rec[f"{it}_f"] = fr[it]; rec[f"{it}_z"] = zr[it]
        match_rows.append(rec)
mdf = pd.DataFrame(match_rows)
print(f"\nMatched pairs (≤100 word diff): {len(mdf)} (median len_diff = {mdf['len_diff'].median():.0f})")

dz_matched = []; dz_orig = []
for it in items:
    diffs = (mdf[f"{it}_f"] - mdf[f"{it}_z"]).dropna()
    dz = diffs.mean()/diffs.std(ddof=1)
    # original d_z (no matching, all pairs at persona level)
    orig_f = df[df.condition=="full"].groupby("persona_id")[it].mean()
    orig_z = df[df.condition=="zero_shot"].groupby("persona_id")[it].mean()
    pers = orig_f.index.intersection(orig_z.index)
    diff_orig = orig_f.loc[pers] - orig_z.loc[pers]
    dz_o = diff_orig.mean()/diff_orig.std(ddof=1)
    dz_matched.append(dz); dz_orig.append(dz_o)
    print(f"  {it:14s}: matched d_z = {dz:+.3f}  (vs all-pairs d_z = {dz_o:+.3f})")

x = np.arange(len(items))
w = 0.4
ax[2].bar(x-w/2, dz_orig, w, label="All pairs", color="#7A7AA0", edgecolor="white", linewidth=0.5)
ax[2].bar(x+w/2, dz_matched, w, label="Length-matched ($\\Delta\\leq 100$ words)", color="#2E5C8A",
          edgecolor="white", linewidth=0.5)
ax[2].axhline(0.8, color="#888", linestyle=(0,(4,4)), linewidth=0.6, alpha=0.6)
ax[2].text(len(items)-0.5, 0.83, "large effect", fontsize=7.5, color="#666", style="italic", ha="right")
ax[2].set_xticks(x)
ax[2].set_xticklabels([i.replace("ec_","").replace("g2_","").title()[:6] for i in items], rotation=20, fontsize=8.5)
ax[2].set_ylabel("Cohen's $d_z$ (Full vs Zero-shot)")
ax[2].set_title("(c) Effect size at matched length", loc="left", fontweight="semibold")
ax[2].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=8.5)
ax[2].set_ylim(-0.2, max(dz_orig)*1.15 if max(dz_orig)>0 else 1.0)

plt.tight_layout()
plt.savefig(FIG_DIR / "length_robustness.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR / "length_robustness.svg", bbox_inches="tight")
plt.close()
print("\nSaved length_robustness.pdf")

# ============================================================
# OLS table: full coef with vs without length covariate
# ============================================================
print("\nOLS: full vs zero-shot, with vs without log(words) covariate")
print(f"{'Item':16s}  {'no-length b_full':>16s}  {'with log_w b_full':>18s}  reduction")
df["log_w"] = np.log(df["word_count"].clip(lower=1))
df["cond_full"] = (df.condition=="full").astype(int)
df["cond_nf"]   = (df.condition=="no_formulation").astype(int)
items_ols = ["clarity","relevance","importance","g2_narrative","ec_strategies","ec_appraisals","ec_memory","ec_threat","ec_triggers"]
for it in items_ols:
    sub = df[df[it].notna()]
    if len(sub) < 100: continue
    m1 = smf.ols(f"{it} ~ cond_full + cond_nf", data=sub).fit()
    m2 = smf.ols(f"{it} ~ cond_full + cond_nf + log_w", data=sub).fit()
    b1 = m1.params["cond_full"]; b2 = m2.params["cond_full"]
    red = (1 - b2/b1)*100
    print(f"  {it:14s}: {b1:+.3f}              {b2:+.3f}              {red:+.1f}%")
