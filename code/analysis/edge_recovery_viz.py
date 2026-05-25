"""Edge-recovery visualization: 3-panel network diagram showing the Ehlers & Clark graph
with edges weighted/coloured by the judge's recovery probability per condition.
"""
import json, csv, pathlib, math
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.collections import PatchCollection

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
SVG_DIR = pathlib.Path("figures_svg")
SVG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family":"DejaVu Sans","font.size":10,
    "axes.titlesize":12,"axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.spines.bottom":False,
})

# Load records
import importlib.util
spec = importlib.util.spec_from_file_location("ana", "_edge_probe_analysis.py")
# Just load records ourselves
COMPONENTS = ["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
SHORT = {"Triggers":"Trig","Negative Appraisals":"NegApp","Memory":"Mem","Threat":"Threat","Maladaptive Strategies":"Strat"}
DIRECTED_EDGES = [(a,b) for a in COMPONENTS for b in COMPONENTS if a!=b]
def _field(a,b): return f"{a.replace(' ','_')}__to__{b.replace(' ','_')}"

# Load probe predictions
preds = {}
for line in open("vignette_crafter/data/edge_probe/edge_probe_deepseek-v4-flash.jsonl", encoding="utf-8"):
    r = json.loads(line.strip())
    if r.get("parse_error"): continue
    preds[r["vignette_id"]] = {(a,b): int(r[_field(a,b)]) for a,b in DIRECTED_EDGES}

eval_rows = list(csv.DictReader(open("vignette_crafter/data/eval_vignettes_330.csv", encoding="utf-8-sig")))
gt_weights = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    e = {}
    for k,w in d.get("agg_edges",{}).items():
        if " -- " in k:
            a,b = k.split(" -- "); e[(a,b)] = float(w)
    gt_weights[str(d["persona_id"])] = e

# Per-condition, per-edge:
#   p_active = P(judge=1 | weight > 0)
#   p_inactive = P(judge=1 | weight = 0)
recovery = defaultdict(lambda: defaultdict(lambda: {"active_yes":0,"active_n":0,"inactive_yes":0,"inactive_n":0}))
for v in eval_rows:
    vid = v["vignette_id"]; pid = v["persona_id"]; cond = v["condition"]
    if vid not in preds: continue
    pgt = gt_weights.get(pid, {})
    for (a,b) in DIRECTED_EDGES:
        w = pgt.get((a,b), 0.0); pred = preds[vid][(a,b)]
        cell = recovery[cond][(a,b)]
        if w > 0:
            cell["active_n"] += 1; cell["active_yes"] += pred
        else:
            cell["inactive_n"] += 1; cell["inactive_yes"] += pred

# ════════════════════════════════════════════════════════════════════
# FIGURE: 3-panel network graph, edges coloured by P(judge=1 | active)
# ════════════════════════════════════════════════════════════════════
# Pentagonal layout
node_pos = {}
N = len(COMPONENTS); R = 1.0
for i, comp in enumerate(COMPONENTS):
    angle = math.pi/2 + 2*math.pi*i/N
    node_pos[comp] = (R*math.cos(angle), R*math.sin(angle))

COND_TITLES = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}
COND_SUBTITLE = {
    "full": "Graph + self-report + demographics prompted",
    "no_formulation": "Self-report + demographics prompted",
    "zero_shot": "Demographics only prompted",
}

cmap = mpl.colormaps["RdYlBu_r"]  # red=high, blue=low

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, cond in zip(axes, ["full","no_formulation","zero_shot"]):
    # Draw nodes
    for comp, (x,y) in node_pos.items():
        ax.scatter([x], [y], s=2200, color="#fafafa", edgecolor="#222", linewidth=1.5, zorder=3)
        ax.text(x, y, SHORT[comp], ha="center", va="center", fontsize=10, fontweight="semibold", zorder=4)
    # Draw edges
    for (a,b) in DIRECTED_EDGES:
        cell = recovery[cond][(a,b)]
        p_active = cell["active_yes"]/cell["active_n"] if cell["active_n"] else 0
        x0,y0 = node_pos[a]; x1,y1 = node_pos[b]
        # Small offset so reciprocal edges don't overlap
        dx, dy = x1-x0, y1-y0
        L = math.sqrt(dx*dx+dy*dy)
        ox, oy = -dy/L*0.04, dx/L*0.04  # perpendicular offset
        arrow = FancyArrowPatch(
            (x0+ox+dx*0.18, y0+oy+dy*0.18),
            (x0+ox+dx*0.82, y0+oy+dy*0.82),
            arrowstyle="->,head_width=0.18,head_length=0.30",
            color=cmap(p_active),
            linewidth=0.5 + 5*p_active,
            alpha=0.35 + 0.65*p_active,
            zorder=2,
            connectionstyle="arc3,rad=0",
        )
        ax.add_patch(arrow)
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.20, 1.40)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(COND_TITLES[cond], fontweight="semibold", pad=6, fontsize=12)

# Single colorbar across the figure
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar_ax = fig.add_axes([0.20, 0.04, 0.60, 0.030])
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cbar.set_label("P(judge recovers edge $A\\!\\to\\!B$ in vignette $\\mid$ persona had edge active)", fontsize=10)
cbar.ax.tick_params(labelsize=9)

plt.tight_layout(rect=[0, 0.08, 1, 1.0])
plt.savefig(FIG_DIR/"edge_recovery_graph.pdf", bbox_inches="tight", dpi=300)
plt.savefig(SVG_DIR/"edge_recovery_graph.svg", bbox_inches="tight")
plt.close()
print(f"saved edge_recovery_graph.pdf + .svg")

# Print summary numbers used by the table
print("\nSummary: P(judge=1 | edge active) and P(judge=1 | edge inactive), by condition\n")
for cond in ["full","no_formulation","zero_shot"]:
    ya = sum(recovery[cond][e]["active_yes"] for e in DIRECTED_EDGES)
    na = sum(recovery[cond][e]["active_n"]   for e in DIRECTED_EDGES)
    yi = sum(recovery[cond][e]["inactive_yes"] for e in DIRECTED_EDGES)
    ni = sum(recovery[cond][e]["inactive_n"]   for e in DIRECTED_EDGES)
    print(f"  {cond:<18} active: {ya}/{na} = {ya/na:.3f}    inactive: {yi}/{ni} = {yi/ni:.3f}    gap = {ya/na - yi/ni:+.3f}")
