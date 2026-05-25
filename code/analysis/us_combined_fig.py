"""User-study figure: bars = P(AI authorship) by model x condition; line overlay = mean CVI score on right y-axis."""
import openpyxl, pathlib
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")

mpl.rcParams.update({
    "font.family": "DejaVu Sans","font.size": 10,
    "axes.titlesize": 11,"axes.spines.top": False,
    "axes.grid": True,"grid.alpha": 0.25,"grid.linewidth": 0.5,
})

wb = openpyxl.load_workbook("user_study.xlsx", data_only=True); ws = wb["dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
rows = [dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
real = [r for r in rows if r["condition"] != "attention_check"]
for r in real:
    for k in ["clarity","relevance","importance","authorship_ai"]:
        r[k] = int(r[k]) if r[k] is not None else None
    r["cvi"] = np.mean([r["clarity"], r["relevance"], r["importance"]])

MODELS = ["claude-haiku-4-5","claude-sonnet-4-6","deepseek-chat","deepseek-reasoner",
          "gemini-2.5-flash","gemini-2.5-pro","gpt-4o-mini","gpt-5.4","gpt-5.4-mini",
          "qwen2.5-32b","qwen3.6-35b"]
# Order by full-condition AI rate
ai_full = {}
for m in MODELS:
    sub = [r for r in real if r["model"]==m and r["condition"]=="full"]
    ai_full[m] = np.mean([r["authorship_ai"] for r in sub]) if sub else 0
models = sorted(MODELS, key=lambda m: ai_full[m])

CONDS = ["full","no_formulation","zero_shot"]
COND_COLOR = {"full":"#2E5C8A","no_formulation":"#E08E45","zero_shot":"#A03830"}
COND_LBL = {"full":"Full","no_formulation":"No-form.","zero_shot":"Zero-shot"}

fig, ax_left = plt.subplots(figsize=(12, 4.8))
x = np.arange(len(models)); width = 0.27

# Bars = AI attribution
for i, c in enumerate(CONDS):
    rates = []; errs = []
    for m in models:
        sub = [r for r in real if r["model"]==m and r["condition"]==c]
        if sub:
            p = np.mean([r["authorship_ai"] for r in sub])
            n = len(sub); z = 1.96
            den = 1 + z**2/n
            half = z/den * np.sqrt(p*(1-p)/n + z**2/(4*n**2))
            rates.append(p); errs.append(half)
        else:
            rates.append(0); errs.append(0)
    ax_left.bar(x+(i-1)*width, rates, width, yerr=errs,
                label=COND_LBL[c], color=COND_COLOR[c],
                edgecolor="white", linewidth=0.5,
                error_kw={"ecolor":"#333","linewidth":1.0,"capsize":2.5})

ax_left.set_xticks(x)
ax_left.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
ax_left.set_ylabel("P(clinician attributes vignette to AI)", labelpad=8, color="#222")
ax_left.set_ylim(0, 1.05)
ax_left.set_yticks([0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
ax_left.axhline(0.5, color="#888", linestyle=(0,(4,4)), linewidth=0.8, alpha=0.7)
ax_left.text(len(models)-0.4, 0.52, "chance", fontsize=8.5, color="#666", style="italic")
ax_left.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9, ncol=3)

# Right y-axis = mean CVI score
ax_right = ax_left.twinx()
ax_right.spines["top"].set_visible(False)
markers = {"full":"o","no_formulation":"s","zero_shot":"^"}
for i, c in enumerate(CONDS):
    cvis = []
    for m in models:
        sub = [r for r in real if r["model"]==m and r["condition"]==c]
        cvis.append(np.mean([r["cvi"] for r in sub]) if sub else np.nan)
    ax_right.plot(x+(i-1)*width, cvis, color=COND_COLOR[c],
                  marker=markers[c], markersize=6, linewidth=0,
                  markerfacecolor="white", markeredgewidth=1.5)
    # Connect with thin line of same color
    ax_right.plot(x+(i-1)*width, cvis, color=COND_COLOR[c], linewidth=0.7, alpha=0.5)
ax_right.set_ylabel("Mean clinician CVI score (1–3, higher = better)", labelpad=10, color="#222")
ax_right.set_ylim(1.0, 3.05)
ax_right.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
ax_right.grid(False)

# Legend for the secondary axis
from matplotlib.lines import Line2D
secondary_legend = [Line2D([0],[0], color=COND_COLOR[c], marker=markers[c], markersize=6,
                            markerfacecolor="white", markeredgewidth=1.5, linewidth=0.7, alpha=0.7,
                            label=f"CVI {COND_LBL[c]}") for c in CONDS]
ax_right.legend(handles=secondary_legend, loc="upper right",
                frameon=True, framealpha=0.95, edgecolor="#333", fontsize=9)

plt.tight_layout()
plt.savefig(FIG_DIR/"us_ai_detection_with_cvi.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR/"us_ai_detection_with_cvi.svg", bbox_inches="tight")
plt.close()
print(f"saved us_ai_detection_with_cvi.pdf + .svg")
