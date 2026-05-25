"""Analyse external edge-probe JSONL output and produce the manuscript tables.

Run AFTER:
    cd vignette_crafter
    python scripts/run_edge_probe.py deepseek-v4-flash

Produces:
- edge_probe_summary_by_condition.csv  -- pooled precision/recall/F1/MCC/AC1 by condition
- edge_probe_by_weight_band.csv        -- judge present rate by weight band & condition
- edge_probe_by_edge_type.csv          -- per-edge metrics by condition
- edge_probe_aurroc_by_condition.csv   -- AUC of weight as a predictor of judge=1, per condition
"""
import json, pathlib, csv, math
from collections import defaultdict
import numpy as np

JUDGE = "deepseek-v4-flash"   # change to load a different probe
PROBE_FILE = pathlib.Path(f"vignette_crafter/data/edge_probe/edge_probe_{JUDGE}.jsonl")
EVAL_CSV = pathlib.Path("vignette_crafter/data/eval_vignettes_330.csv")
PERSONA_DIR = pathlib.Path("vignette_crafter/data/output/full/gpt-5.4")

COMPONENTS = ["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
DIRECTED_EDGES = [(a,b) for a in COMPONENTS for b in COMPONENTS if a!=b]
def _field(a,b): return f"{a.replace(' ','_')}__to__{b.replace(' ','_')}"

# ── Load probe predictions ────────────────────────────────────────────────
preds = {}  # vignette_id -> {edge: 0/1}
parse_fail = 0
for line in open(PROBE_FILE, encoding="utf-8"):
    r = json.loads(line.strip())
    if r.get("parse_error"): parse_fail += 1; continue
    preds[r["vignette_id"]] = {(a,b): int(r[_field(a,b)]) for a,b in DIRECTED_EDGES}
print(f"Probe predictions loaded: {len(preds)} vignettes ({parse_fail} parse errors)")

# ── Load eval set metadata + persona ground truth ────────────────────────
eval_rows = list(csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")))
gt_weights = {}  # persona_id -> {(a,b): weight}
for p in PERSONA_DIR.glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    edges = {}
    for k, w in d.get("agg_edges", {}).items():
        if " -- " in k:
            a, b = k.split(" -- "); edges[(a,b)] = float(w)
    gt_weights[str(d["persona_id"])] = edges

# ── Build per-vignette records ────────────────────────────────────────────
records = []  # one row per (vignette, edge)
for v in eval_rows:
    vid = v["vignette_id"]; pid = v["persona_id"]
    if vid not in preds: continue
    cond = v["condition"]; model = v["model"]
    pgt = gt_weights.get(pid, {})
    for (a, b) in DIRECTED_EDGES:
        weight = pgt.get((a, b), 0.0)
        gold = 1 if weight > 0 else 0
        pred = preds[vid][(a, b)]
        band = ("high" if weight > 0.5 else "medium" if weight >= 0.1 else "low" if weight > 0 else "zero")
        records.append({"vignette_id":vid, "persona_id":pid, "model":model, "condition":cond,
                        "edge_src":a, "edge_dst":b, "weight":weight, "weight_band":band,
                        "gold":gold, "pred":pred})

with open("edge_probe_records.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0].keys())); w.writeheader(); w.writerows(records)
print(f"Total (vignette, edge) records: {len(records)}")

# ── Headline 1: Precision/Recall/F1/MCC/AC1 by condition ─────────────────
def classify(records):
    n = len(records)
    tp = sum(1 for r in records if r["gold"]==1 and r["pred"]==1)
    tn = sum(1 for r in records if r["gold"]==0 and r["pred"]==0)
    fp = sum(1 for r in records if r["gold"]==0 and r["pred"]==1)
    fn = sum(1 for r in records if r["gold"]==1 and r["pred"]==0)
    prec = tp/(tp+fp) if (tp+fp) else float("nan")
    rec  = tp/(tp+fn) if (tp+fn) else float("nan")
    spec = tn/(tn+fp) if (tn+fp) else float("nan")
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 and not math.isnan(prec) else float("nan")
    bal  = (rec+spec)/2 if not math.isnan(rec) and not math.isnan(spec) else float("nan")
    den  = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc  = (tp*tn - fp*fn)/den if den>0 else 0.0
    po = (tp+tn)/n; p1=(tp+fn)/n; p2=(tp+fp)/n; pi=(p1+p2)/2; pe=2*pi*(1-pi)
    ac1 = (po-pe)/(1-pe) if pe<1 else 1.0
    return {"n":n, "P":round(prec,3),"R":round(rec,3),"F1":round(f1,3),
            "BAcc":round(bal,3),"MCC":round(mcc,3),"AC1":round(ac1,3),
            "tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "p_gt_1":round(p1,3),"p_pred_1":round(p2,3)}

print("\n=== Edge presence: judge vs prompted GT, by condition ===")
print(f"{'condition':<18} {'n':>6} {'P':>5} {'R':>5} {'F1':>5} {'BAcc':>5} {'MCC':>6} {'AC1':>6} {'p_GT':>5} {'p_J':>5}")
cond_rows = []
for cond in ["full","no_formulation","zero_shot"]:
    sub = [r for r in records if r["condition"]==cond]
    m = classify(sub); m["condition"] = cond; cond_rows.append(m)
    print(f"{cond:<18} {m['n']:>6} {m['P']:>5.2f} {m['R']:>5.2f} {m['F1']:>5.2f} {m['BAcc']:>5.2f} {m['MCC']:>+6.2f} {m['AC1']:>+6.2f} {m['p_gt_1']:>5.2f} {m['p_pred_1']:>5.2f}")
with open("edge_probe_summary_by_condition.csv","w",newline="",encoding="utf-8") as f:
    cols = ["condition","n","P","R","F1","BAcc","MCC","AC1","tp","tn","fp","fn","p_gt_1","p_pred_1"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(cond_rows)

# ── Headline 2: Edge-weight modulation (P(judge=1) by weight band, by condition) ──
print("\n=== P(judge says edge present) by weight band × condition ===")
print(f"{'condition':<18} {'high(>0.5)':>12} {'med(0.1-0.5)':>14} {'low(<0.1)':>11} {'zero(=0)':>10}")
band_rows = []
for cond in ["full","no_formulation","zero_shot"]:
    line = f"{cond:<18}"
    row = {"condition": cond}
    for band in ["high","medium","low","zero"]:
        sub = [r for r in records if r["condition"]==cond and r["weight_band"]==band]
        if sub:
            mp = np.mean([r["pred"] for r in sub])
            line += f" {mp:>6.3f} (n={len(sub):>4})" if band=="high" else (
                    f" {mp:>6.3f} (n={len(sub):>5})" if band=="medium" else (
                    f" {mp:>6.3f} (n={len(sub):>3})" if band=="low" else f" {mp:>6.3f} (n={len(sub):>3})"))
            row[f"{band}_n"] = len(sub); row[f"{band}_pred1"] = round(float(mp), 4)
    print(line)
    band_rows.append(row)
with open("edge_probe_by_weight_band.csv","w",newline="",encoding="utf-8") as f:
    cols = ["condition","high_n","high_pred1","medium_n","medium_pred1","low_n","low_pred1","zero_n","zero_pred1"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(band_rows)

# ── Headline 3: AUC of weight as a predictor of pred=1, per condition ────
try:
    from sklearn.metrics import roc_auc_score
    print("\n=== ROC-AUC: edge weight as predictor of judge's pred=1, per condition ===")
    auc_rows = []
    for cond in ["full","no_formulation","zero_shot"]:
        sub = [r for r in records if r["condition"]==cond]
        ys = [r["pred"] for r in sub]; ws = [r["weight"] for r in sub]
        if len(set(ys)) > 1:
            auc = roc_auc_score(ys, ws)
            print(f"  {cond:<18} AUC = {auc:.3f} (n={len(sub)})")
            auc_rows.append({"condition":cond, "n":len(sub), "auc":round(float(auc),4)})
    with open("edge_probe_aurroc_by_condition.csv","w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["condition","n","auc"]); w.writeheader(); w.writerows(auc_rows)
except ImportError:
    print("(sklearn not available, skipping AUC)")

# ── Headline 4: Per-edge-type metrics in full condition ─────────────────
print("\n=== Per-edge-type metrics, FULL condition only ===")
print(f"{'A -> B':<48} {'n':>5} {'P':>5} {'R':>5} {'F1':>5} {'MCC':>6}")
edge_rows = []
for a,b in DIRECTED_EDGES:
    sub = [r for r in records if r["condition"]=="full" and r["edge_src"]==a and r["edge_dst"]==b]
    if not sub: continue
    m = classify(sub); m["edge_src"]=a; m["edge_dst"]=b; edge_rows.append(m)
    sgn = "+" if m['MCC']>=0 else "-"
    print(f"{a+' -> '+b:<48} {m['n']:>5} {m['P']:>5.2f} {m['R']:>5.2f} {m['F1']:>5.2f} {sgn}{abs(m['MCC']):>5.2f}")
with open("edge_probe_by_edge_type.csv","w",newline="",encoding="utf-8") as f:
    cols = ["edge_src","edge_dst","n","P","R","F1","BAcc","MCC","AC1","tp","tn","fp","fn","p_gt_1","p_pred_1"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(edge_rows)

print("\nDONE.")
