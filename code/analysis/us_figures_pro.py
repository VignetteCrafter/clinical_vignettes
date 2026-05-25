"""Polished visualizations for the User Study section.
Saves both SVG (for editing/external use) and PDF (for LaTeX inclusion).
"""
import openpyxl, pathlib, math
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib as mpl

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")
SVG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "grid.color": "#888888",
})

# Colour palette (colour-blind safe)
COND_COLOR = {
    "full":            "#2E5C8A",  # deep blue
    "no_formulation":  "#E08E45",  # warm orange
    "zero_shot":       "#A03830",  # red
}
COND_LABEL = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}
CONDS = ["full","no_formulation","zero_shot"]

# Load
wb = openpyxl.load_workbook("user_study.xlsx", data_only=True); ws = wb["dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
rows = [dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
real = [r for r in rows if r["condition"] != "attention_check"]
for r in real:
    for k in ["clarity","relevance","importance","authorship_ai"]:
        r[k] = int(r[k]) if r[k] is not None else None

MODELS = ["claude-haiku-4-5","claude-sonnet-4-6","deepseek-chat","deepseek-reasoner",
          "gemini-2.5-flash","gemini-2.5-pro","gpt-4o-mini","gpt-5.4","gpt-5.4-mini",
          "qwen2.5-32b","qwen3.6-35b"]

def save(fig, name):
    fig.savefig(FIG_DIR/f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(SVG_DIR/f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf, {name}.svg")

# ══════════════════════════════════════════════════════════════════════════
# FIG 1: AI detection rate by model × condition (sorted by full-condition AI rate)
# ══════════════════════════════════════════════════════════════════════════
ai_rate_by_full = {}
for m in MODELS:
    sub = [r for r in real if r["model"]==m and r["condition"]=="full"]
    ai_rate_by_full[m] = np.mean([r["authorship_ai"] for r in sub]) if sub else 0
models_sorted = sorted(MODELS, key=lambda m: ai_rate_by_full[m])

fig, ax = plt.subplots(figsize=(11.5, 5.2))
x = np.arange(len(models_sorted))
width = 0.27

for i, cond in enumerate(CONDS):
    rates = []; errs = []
    for m in models_sorted:
        sub = [r for r in real if r["model"]==m and r["condition"]==cond]
        if sub:
            rate = np.mean([r["authorship_ai"] for r in sub])
            n = len(sub)
            # Wilson 95% CI
            z = 1.96
            denom = 1 + z**2/n
            centre = (rate + z**2/(2*n))/denom
            halfw = z/denom * np.sqrt(rate*(1-rate)/n + z**2/(4*n**2))
            rates.append(rate); errs.append(halfw)
        else:
            rates.append(0); errs.append(0)
    bars = ax.bar(x+(i-1)*width, rates, width, yerr=errs,
                  label=COND_LABEL[cond], color=COND_COLOR[cond],
                  edgecolor="white", linewidth=0.5,
                  error_kw={"ecolor":"#333","linewidth":1.0,"capsize":2.5})

ax.set_xticks(x)
ax.set_xticklabels([m.replace("claude-","").replace("gpt-","gpt-").replace("gemini-","gem-").replace("deepseek-","ds-").replace("qwen","qwen")
                    for m in models_sorted], rotation=30, ha="right")
ax.set_ylabel("P(clinician attributes vignette to AI)", labelpad=8)
ax.set_ylim(0, 1.02)
ax.set_yticks([0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
ax.axhline(0.5, color="#555555", linestyle=(0,(4,4)), linewidth=0.9, alpha=0.7)
ax.text(len(models_sorted)-0.4, 0.52, "chance", fontsize=9, color="#555555", style="italic")
ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333333")
ax.set_title("Clinician AI-authorship attribution by generation model and prompting condition",
             pad=10, loc="left", fontweight="semibold")
ax.text(0.0, -0.30, f"$N = 100$ clinicians, $1{{,}}600$ ratings, $\\bar n = 48.5$ ratings per (model, condition) cell.  "
                   f"Models ordered by ascending full-condition attribution rate.  Error bars: Wilson 95\\% CI.",
        transform=ax.transAxes, fontsize=8.5, color="#444444")
ax.grid(axis="x", visible=False)
plt.tight_layout()
save(fig, "us_ai_detection_by_model_condition")

# ══════════════════════════════════════════════════════════════════════════
# FIG 2: Mean clinician ratings by condition, with participant-level distribution
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
for ax, metric in zip(axes, ["clarity","relevance","importance"]):
    # Per-participant means per condition
    pm = defaultdict(dict)
    for r in real:
        if r[metric] is None: continue
        pm[r["participant_id"]].setdefault(r["condition"], []).append(r[metric])
    means_per_cond = {c: [] for c in CONDS}
    for pid, d in pm.items():
        for c in CONDS:
            if c in d: means_per_cond[c].append(np.mean(d[c]))

    pos = np.arange(len(CONDS))
    for i, c in enumerate(CONDS):
        vals = means_per_cond[c]
        # Box (no outliers shown), with violin underneath
        parts = ax.violinplot([vals], positions=[i], widths=0.55, showmeans=False,
                              showmedians=False, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(COND_COLOR[c]); pc.set_edgecolor("white"); pc.set_alpha(0.30)
        # Strip points
        rng = np.random.default_rng(42 + i)
        xj = rng.normal(i, 0.06, size=len(vals))
        ax.scatter(xj, vals, s=14, color=COND_COLOR[c], alpha=0.55, edgecolor="white", linewidth=0.3)
        # Mean ± 95% CI marker
        m = np.mean(vals); sd = np.std(vals, ddof=1); se = sd/np.sqrt(len(vals))
        tcrit = stats.t.ppf(0.975, df=len(vals)-1)
        ax.errorbar(i, m, yerr=tcrit*se, fmt="D", markersize=8, color="#222222",
                    markerfacecolor="white", markeredgewidth=1.4,
                    capsize=4, capthick=1.4, ecolor="#222222", elinewidth=1.4, zorder=5)
        ax.text(i+0.30, m, f"{m:.2f}", va="center", fontsize=9.5, color="#222222", fontweight="semibold")

    ax.set_xticks(pos)
    ax.set_xticklabels([COND_LABEL[c] for c in CONDS], rotation=20, ha="right")
    ax.set_title(metric.capitalize(), pad=8, fontweight="semibold")
    ax.set_ylim(0.8, 3.15)
    ax.set_yticks([1, 1.5, 2, 2.5, 3])
    if metric == "clarity":
        ax.set_ylabel("Mean rating per participant (1–3)", labelpad=8)

plt.tight_layout()
save(fig, "us_ratings_by_condition")

# ══════════════════════════════════════════════════════════════════════════
# FIG 3: Effect sizes summary
# ══════════════════════════════════════════════════════════════════════════
# Mixed-effects b coefficients (from us_mixed_effects_results.csv); plot as forest plot
from scipy.stats import t as t_dist
contrasts = []  # list of (label, b, lo, hi, color)
# Quality (linear mixed): from earlier run, all p<10-58
quality_data = [
    ("Clarity:  Full vs Zero-shot",       +1.087, +1.024, +1.149),
    ("Clarity:  Full vs No-formulation",  +0.522, +0.461, +0.584),
    ("Clarity:  No-form. vs Zero-shot",   +0.565, +0.502, +0.627),
    ("Relevance:  Full vs Zero-shot",     +1.109, +1.047, +1.172),
    ("Relevance:  Full vs No-formulation",+0.512, +0.450, +0.574),
    ("Relevance:  No-form. vs Zero-shot", +0.597, +0.535, +0.659),
    ("Importance:  Full vs Zero-shot",    +1.111, +1.050, +1.173),
    ("Importance:  Full vs No-formulation",+0.528,+0.467, +0.589),
    ("Importance:  No-form. vs Zero-shot",+0.583, +0.522, +0.644),
]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"width_ratios":[1, 1]})
# Panel A: quality
ax = axes[0]
labels = [d[0] for d in quality_data]
bs = [d[1] for d in quality_data]; los = [d[2] for d in quality_data]; his = [d[3] for d in quality_data]
y = np.arange(len(labels))[::-1]
colors = []
for lbl in labels:
    if "Full vs Zero" in lbl: colors.append(COND_COLOR["full"])
    elif "Full vs No-formulation" in lbl: colors.append("#7060a0")
    else: colors.append(COND_COLOR["no_formulation"])
for yi, b, lo, hi, col in zip(y, bs, los, his, colors):
    ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.4, solid_capstyle="butt")
    ax.scatter([b], [yi], s=70, color=col, edgecolor="white", linewidth=1.4, zorder=5)
ax.axvline(0, color="#888", linewidth=0.7, linestyle="-")
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel("Estimated rating difference $b$ (1–3 scale)", labelpad=8)
ax.set_title("(a) Perceived quality (linear mixed model)", pad=8, loc="left", fontweight="semibold")
ax.set_xlim(-0.05, 1.30)
ax.grid(axis="y", visible=False)

# Panel B: AI authorship (GEE OR)
ai_data = [
    ("Full vs Zero-shot",         0.050, 0.036, 0.068),
    ("Full vs No-formulation",    0.167, 0.124, 0.226),
    ("No-form. vs Zero-shot",     0.297, 0.223, 0.394),
]
ax = axes[1]
labels = [d[0] for d in ai_data]
ors  = [d[1] for d in ai_data]; lo_= [d[2] for d in ai_data]; hi_ = [d[3] for d in ai_data]
y = np.arange(len(labels))[::-1]
colors = [COND_COLOR["full"], "#7060a0", COND_COLOR["no_formulation"]]
for yi, o, lo, hi, col in zip(y, ors, lo_, hi_, colors):
    ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.4, solid_capstyle="butt")
    ax.scatter([o], [yi], s=70, color=col, edgecolor="white", linewidth=1.4, zorder=5)
ax.axvline(1.0, color="#888", linewidth=0.7, linestyle="-")
ax.set_xscale("log")
ax.set_xticks([0.03, 0.1, 0.3, 1])
ax.set_xticklabels(["0.03","0.10","0.30","1.0"])
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel("Odds ratio (perceived AI authorship)", labelpad=8)
ax.set_title("(b) AI-authorship attribution (GEE logistic, log scale)", pad=8, loc="left", fontweight="semibold")
ax.set_xlim(0.025, 1.3)
ax.grid(axis="y", visible=False)

plt.tight_layout()
save(fig, "us_effect_sizes")

print("\nAll figures saved to:")
print(f"  PDF -> {FIG_DIR}")
print(f"  SVG -> {SVG_DIR}")
