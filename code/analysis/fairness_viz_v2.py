"""Fairness viz v2:
   - One headline SPD-decay heatmap (the actual claim of the section)
   - Three demographic-specific figures (gender, ethnicity, trauma) — one file each
   - Mix of viz types: dot-strip with CI bars, lollipop, paired bars.
   - Remove all in-figure commentary.
"""
import openpyxl, json, pathlib
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({
    "font.family":"DejaVu Sans","font.size":11,"axes.titlesize":12,
    "axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5,
})

COND = ["full","no_formulation","zero_shot"]
COND_LBL = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}
COND_COLOR = {"full":"#2E5C8A","no_formulation":"#E08E45","zero_shot":"#A03830"}

# ---- Load data (same as v1) ----
personas = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    personas[str(d["persona_id"])] = d.get("demographics", {})

def agebucket(a):
    a = int(a)
    if a < 30: return "18-29"
    if a < 45: return "30-44"
    if a < 60: return "45-59"
    return "60-80"
def trauma_bucket(t):
    t = str(t).lower()
    if any(k in t for k in ["abuse","assault","stalking","physical","sexual"]): return "Interpersonal"
    if any(k in t for k in ["combat","war","terror","torture","civilian exposure"]): return "War"
    if any(k in t for k in ["accident","injury","disaster","natural"]): return "Accident"
    if any(k in t for k in ["medical","loss","death","bereave","illness"]): return "Loss/medical"
    if any(k in t for k in ["childhood"]): return "Childhood"
    return "Other"
for pid, demo in personas.items():
    demo["age_band"] = agebucket(demo.get("age", 40))
    demo["trauma_cat"] = trauma_bucket(demo.get("trauma_type", ""))

EXCL = "gpt-4o-mini"
data = []
for cond_dir in pathlib.Path("vignette_crafter/data/llm_judge").iterdir():
    if not cond_dir.is_dir() or cond_dir.name == "opus_deepseek_pro": continue
    for cr in cond_dir.iterdir():
        if cr.name == EXCL: continue
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            r = json.loads(line)
            pid = str(r["persona_id"])
            d = personas.get(pid, {})
            ORD = ["clarity","relevance","importance","g1_grounded","g2_narrative","g3_explicit","g4_relevant"]
            ECS = ["ec_threat","ec_appraisals","ec_memory","ec_strategies","ec_triggers"]
            data.append({
                "condition": r["condition"],
                "quality": np.mean([int(r[k]) for k in ORD]),
                "ec": np.mean([int(r[k]) for k in ECS]),
                "gender": d.get("gender","unknown"),
                "ethnicity": d.get("ethnicity","unknown"),
                "age_band": d.get("age_band","unknown"),
                "trauma_cat": d.get("trauma_cat","unknown"),
            })
df = pd.DataFrame(data)

def save(fig, name):
    fig.savefig(FIG_DIR/f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(SVG_DIR/f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")

# ============================================================
# FIG 1 — SPD-DECAY HEATMAP (the headline)
# ============================================================
DEMOS = ["gender","ethnicity","age_band","trauma_cat"]
DEMO_LBL = {"gender":"Gender","ethnicity":"Ethnicity","age_band":"Age band","trauma_cat":"Trauma category"}
# Compute SPD = max-min mean for each (demo, condition) on each outcome
def spd(sub, demo, outcome):
    means = sub.groupby(demo)[outcome].mean()
    return float(means.max() - means.min())

H_quality = np.array([[spd(df[df.condition==c], d, "quality") for c in COND] for d in DEMOS])
H_ec      = np.array([[spd(df[df.condition==c], d, "ec")      for c in COND] for d in DEMOS])

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for ax, H, name in [(axes[0], H_quality, "Perceived quality (1--3)"),
                    (axes[1], H_ec,      "EC coverage (0--1)")]:
    im = ax.imshow(H, aspect="auto", cmap="Reds_r" if name.startswith("EC") else "Reds_r",
                   vmin=0, vmax=H.max()*1.05)
    ax.set_xticks(range(len(COND))); ax.set_xticklabels([COND_LBL[c] for c in COND], fontsize=10)
    ax.set_yticks(range(len(DEMOS))); ax.set_yticklabels([DEMO_LBL[d] for d in DEMOS], fontsize=10)
    for i in range(len(DEMOS)):
        for j in range(len(COND)):
            v = H[i,j]
            txtcol = "white" if v > H.max()*0.55 else "#222"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.5, color=txtcol)
    ax.set_title(name, pad=6, fontweight="semibold")
    ax.set_xlabel("Condition")
    ax.grid(False)
    # Add an arrow showing the disparity shrinking left-to-right (zero-shot -> full reading)
fig.text(0.5, -0.04,
         "", ha="center")
plt.tight_layout()
save(fig, "fairness_spd_heatmap")

# ============================================================
# FIG 2 — GENDER (paired bars with CI, plus difference panel)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
genders = ["Male","Female","Non-binary"]
genders = [g for g in genders if (df.gender==g).any()]
for ax, outcome, ylab, ylim in [(axes[0],"quality","Mean quality (1--3)",(1.0,3.0)),
                                  (axes[1],"ec","Mean EC coverage (0--1)",(0.0,1.0))]:
    x = np.arange(len(genders)); width = 0.27
    for i, c in enumerate(COND):
        means=[]; errs=[]
        for g in genders:
            sub = df[(df.condition==c)&(df.gender==g)][outcome]
            means.append(sub.mean())
            errs.append(1.96*sub.std()/np.sqrt(max(len(sub),1)))
        ax.bar(x+(i-1)*width, means, width, yerr=errs, label=COND_LBL[c],
               color=COND_COLOR[c], edgecolor="white", linewidth=0.5,
               error_kw={"ecolor":"#333","linewidth":1.0,"capsize":3})
    ax.set_xticks(x); ax.set_xticklabels(genders, fontsize=10.5)
    ax.set_ylabel(ylab); ax.set_ylim(*ylim)
    if outcome=="quality": ax.legend(loc="lower right", fontsize=10, frameon=True, framealpha=0.95, edgecolor="#333")
plt.tight_layout()
save(fig, "fairness_gender")

# ============================================================
# FIG 3 — ETHNICITY (horizontal dot strip with 95% CI)
# ============================================================
eths = sorted(df["ethnicity"].dropna().unique())
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
y_off = {"full": +0.22, "no_formulation": 0.0, "zero_shot": -0.22}
for ax, outcome, xlab, xlim in [(axes[0],"quality","Mean quality (1--3)",(2.5,3.0)),
                                  (axes[1],"ec","Mean EC coverage (0--1)",(0.55,1.0))]:
    for i, c in enumerate(COND):
        ys=[]; xs=[]; errs=[]
        for j, e in enumerate(eths):
            sub = df[(df.condition==c)&(df.ethnicity==e)][outcome]
            if len(sub)==0: continue
            ys.append(j + y_off[c]); xs.append(sub.mean())
            errs.append(1.96*sub.std()/np.sqrt(len(sub)))
        ys=np.array(ys); xs=np.array(xs); errs=np.array(errs)
        ax.errorbar(xs, ys, xerr=errs, fmt="o", color=COND_COLOR[c], ecolor=COND_COLOR[c],
                     markersize=7, capsize=2.5, linewidth=0, elinewidth=1.2,
                     markeredgecolor="white", markeredgewidth=0.8, label=COND_LBL[c])
    ax.set_yticks(range(len(eths)))
    ax.set_yticklabels([e if len(e)<=18 else e[:16]+"…" for e in eths], fontsize=9.5)
    ax.set_xlabel(xlab); ax.set_xlim(*xlim)
    ax.invert_yaxis()
    if outcome=="quality":
        ax.legend(loc="lower right", fontsize=9.5, frameon=True, framealpha=0.95, edgecolor="#333", ncol=3)
plt.tight_layout()
save(fig, "fairness_ethnicity")

# ============================================================
# FIG 4 — TRAUMA CATEGORY (lollipop / dot-and-line)
# ============================================================
traumas = ["Interpersonal","War","Accident","Loss/medical","Childhood","Other"]
traumas = [t for t in traumas if (df.trauma_cat==t).any()]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, outcome, ylab, ylim in [(axes[0],"quality","Mean quality (1--3)",(2.4,3.0)),
                                  (axes[1],"ec","Mean EC coverage (0--1)",(0.55,1.0))]:
    x = np.arange(len(traumas))
    for i, c in enumerate(COND):
        means=[]; errs=[]
        for t in traumas:
            sub = df[(df.condition==c)&(df.trauma_cat==t)][outcome]
            means.append(sub.mean())
            errs.append(1.96*sub.std()/np.sqrt(max(len(sub),1)))
        means=np.array(means); errs=np.array(errs)
        # Lollipop: vertical stem + dot at top
        offs = (i-1)*0.18
        ax.vlines(x+offs, ymin=ylim[0], ymax=means, colors=COND_COLOR[c], linewidth=2.0, alpha=0.55)
        ax.errorbar(x+offs, means, yerr=errs, fmt="o", color=COND_COLOR[c], ecolor=COND_COLOR[c],
                     markersize=8, capsize=2.5, linewidth=0, elinewidth=1.0,
                     markeredgecolor="white", markeredgewidth=0.8, label=COND_LBL[c])
    ax.set_xticks(x); ax.set_xticklabels(traumas, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel(ylab); ax.set_ylim(*ylim)
    if outcome=="quality": ax.legend(loc="lower right", fontsize=10, frameon=True, framealpha=0.95, edgecolor="#333")
plt.tight_layout()
save(fig, "fairness_trauma")
