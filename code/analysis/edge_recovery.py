"""Edge-level recovery analysis from existing validator data (full condition only).
Headline: does the vignette preserve the prompted directed edges? Does edge weight
modulate prominence/coverage?
"""
import json, pathlib, csv
from collections import defaultdict, Counter
import numpy as np

EXCL = {"gpt-4o-mini"}  # exclude per Appendix
CONDS = ["full"]  # validator only ran on full condition
OUT_DIR = pathlib.Path("vignette_crafter/data/output")

EDGES = [
    ("Triggers","Maladaptive Strategies"),("Triggers","Threat"),("Triggers","Memory"),("Triggers","Negative Appraisals"),
    ("Negative Appraisals","Maladaptive Strategies"),("Negative Appraisals","Threat"),("Negative Appraisals","Memory"),("Negative Appraisals","Triggers"),
    ("Memory","Maladaptive Strategies"),("Memory","Threat"),("Memory","Negative Appraisals"),("Memory","Triggers"),
    ("Threat","Maladaptive Strategies"),("Threat","Memory"),("Threat","Negative Appraisals"),("Threat","Triggers"),
    ("Maladaptive Strategies","Memory"),("Maladaptive Strategies","Negative Appraisals"),("Maladaptive Strategies","Triggers"),("Maladaptive Strategies","Threat"),
]

# ── Load full-condition vignettes ─────────────────────────────────────────
records = []
for crafter_dir in (OUT_DIR/"full").iterdir():
    if not crafter_dir.is_dir() or crafter_dir.name in EXCL: continue
    crafter = crafter_dir.name
    for p in crafter_dir.glob("experiment_*.json"):
        try: d = json.load(open(p, encoding="utf-8"))
        except: continue
        # agg_edges: "A -- B" -> weight
        agg = {}
        for k, w in d.get("agg_edges", {}).items():
            if " -- " in k:
                a, b = k.split(" -- ")
                agg[(a, b)] = float(w)
            elif " | " in k:
                a, b = k.split(" | ")
                agg[(a, b)] = float(w)
        if not agg: continue
        # Final-attempt violations
        attempts = d.get("vignette_attempts", [])
        if not attempts: continue
        final_viol = set()
        for v in attempts[-1].get("violations", []):
            edge_str = v.get("edge", "")
            # edge_str like "A -> B" (with arrow)
            if " -> " in edge_str:
                a, b = edge_str.split(" -> ")
            elif "->" in edge_str:
                a, b = edge_str.split("->")
                a = a.strip(); b = b.strip()
            elif "→" in edge_str:
                a, b = edge_str.split("→")
                a = a.strip(); b = b.strip()
            else:
                continue
            final_viol.add((a, b))
        # Per required edge: pass = not violated; with weight
        for (a, b), w in agg.items():
            if w <= 0: continue
            satisfied = (a, b) not in final_viol
            records.append({
                "crafter": crafter, "persona": d["persona_id"],
                "edge_src": a, "edge_dst": b, "weight": w,
                "satisfied": int(satisfied),
                "weight_band": "high" if w > 0.5 else ("medium" if w >= 0.1 else "low"),
                "n_attempts": d.get("validation_summary",{}).get("attempts"),
                "ultimately_passed": d.get("validation_summary",{}).get("ultimately_passed"),
                "coverage_rate_overall": d.get("edge_coverage_rate"),
            })

print(f"Required-edge records (full, 10 crafters): {len(records)}")
with open("edge_recovery_records.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)

# ── Summary: coverage by crafter ──
print("\n=== Per-crafter edge coverage (full condition) ===")
print(f"{'crafter':<22} {'n_edges':>8} {'%satisfied':>11} {'high(>0.5)':>11} {'med':>7} {'low(<0.1)':>10}")
for crafter in sorted({r["crafter"] for r in records}):
    sub = [r for r in records if r["crafter"]==crafter]
    if not sub: continue
    overall = np.mean([r["satisfied"] for r in sub])
    high = [r for r in sub if r["weight_band"]=="high"]
    med  = [r for r in sub if r["weight_band"]=="medium"]
    low  = [r for r in sub if r["weight_band"]=="low"]
    print(f"{crafter:<22} {len(sub):>8} {overall*100:>10.1f}% "
          f"{np.mean([r['satisfied'] for r in high])*100:>10.1f}% "
          f"{np.mean([r['satisfied'] for r in med])*100:>6.1f}% "
          f"{np.mean([r['satisfied'] for r in low])*100:>9.1f}%")

# ── Coverage by edge weight band, pooled ──
print("\n=== Pooled coverage by weight band (all 10 retained crafters, full condition) ===")
for band in ["high","medium","low"]:
    sub = [r for r in records if r["weight_band"]==band]
    if not sub: continue
    n = len(sub); pct = np.mean([r["satisfied"] for r in sub])*100
    print(f"  {band:<10} (weight {'>0.5' if band=='high' else '0.1-0.5' if band=='medium' else '<0.1'}): {n} edges, {pct:.2f}% satisfied")

# ── Coverage by specific directed edge type ──
print("\n=== Coverage by directed edge type ===")
edge_stats = defaultdict(list)
for r in records:
    edge_stats[(r["edge_src"], r["edge_dst"])].append(r["satisfied"])
print(f"{'A -> B':<60} {'n':>6} {'%sat':>7}  {'mean_w':>7}")
rows = []
for edge in EDGES:
    sub = edge_stats.get(edge, [])
    if not sub: continue
    pct = 100*np.mean(sub)
    ws = [r["weight"] for r in records if (r["edge_src"], r["edge_dst"])==edge]
    print(f"{edge[0]+' -> '+edge[1]:<60} {len(sub):>6} {pct:>6.1f}% {np.mean(ws):>7.3f}")
    rows.append({"edge_src":edge[0],"edge_dst":edge[1],"n":len(sub),
                 "pct_satisfied":round(pct,2),"mean_weight":round(np.mean(ws),3)})

with open("edge_recovery_by_edge_type.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["edge_src","edge_dst","n","pct_satisfied","mean_weight"])
    w.writeheader(); w.writerows(rows)

# ── Headline: is satisfaction probability monotone in weight? ──
print("\n=== Correlation: edge weight -> satisfaction probability (logistic) ===")
from scipy import stats
ws = np.array([r["weight"] for r in records])
ss = np.array([r["satisfied"] for r in records])
# point-biserial correlation
r_pb, p_pb = stats.pointbiserialr(ss, ws)
print(f"  point-biserial r(weight, satisfied) = {r_pb:+.4f}, p = {p_pb:.2e}, n = {len(ss)}")

# Logistic regression: satisfied ~ weight
import statsmodels.api as sm
X = sm.add_constant(ws)
lm = sm.Logit(ss, X).fit(disp=False)
print(f"  logistic regression: P(satisfied) = sigmoid({lm.params[0]:+.3f} + {lm.params[1]:+.3f} * weight)")
print(f"    weight coef SE={lm.bse[1]:.3f}, z={lm.tvalues[1]:+.2f}, p={lm.pvalues[1]:.2e}")
print(f"    OR per unit weight = {np.exp(lm.params[1]):.3f}")

# By weight decile
print(f"\n  By weight quintile:")
quintiles = np.quantile(ws, [0.2, 0.4, 0.6, 0.8])
bins = np.digitize(ws, quintiles)
for q in range(5):
    sel = bins == q
    if sel.sum() > 0:
        wm = ws[sel].mean(); sm_ = ss[sel].mean()
        print(f"    Q{q+1} (mean weight {wm:.2f}): {sm_*100:.1f}% satisfied (n={sel.sum()})")
