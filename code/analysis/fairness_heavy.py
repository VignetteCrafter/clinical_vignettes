"""Heavy-guns fairness analysis.

For each (outcome, demographic) combination:
  - Statistical Parity Difference (SPD): max_g P(Y=1|g) - min_g
  - Disparate Impact Ratio (DIR): min/max of the same
  - Cohen's d for the largest pairwise contrast
  - Theil's L index of between-group inequality
  - Equal-Performance Difference: max-min F1 / MCC / AUC per group (for edge probe)

Then test condition × demographic interactions:
  - Does the formulation reduce demographic disparity?
  - (full_g - zero_g) gap per group, then test for cross-group differences

Outcomes considered:
  - Scaled-judge quality, EC coverage, AI-related items
  - User-study AI attribution (the most direct disparity outcome)
  - Edge-probe F1 / MCC by demographic (performance parity)
"""
import openpyxl, csv, json, pathlib, math
from collections import defaultdict
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ── Load personas ──
personas = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    personas[str(d["persona_id"])] = d.get("demographics", {})

def agebucket(a):
    a = int(a)
    return "18-29" if a<30 else "30-44" if a<45 else "45-59" if a<60 else "60-80"
def trauma_bucket(t):
    t = str(t).lower()
    if any(k in t for k in ["abuse","assault","stalking","physical","sexual"]): return "interpersonal_violence"
    if any(k in t for k in ["combat","war","terror","torture","civilian"]): return "war/violence"
    if any(k in t for k in ["accident","injury","disaster","natural"]): return "accident"
    if any(k in t for k in ["medical","loss","death","bereave","illness"]): return "loss/medical"
    if "childhood" in t: return "childhood"
    return "other"

for pid, d in personas.items():
    d["age_band"] = agebucket(d.get("age",40))
    d["trauma_cat"] = trauma_bucket(d.get("trauma_type",""))

# ── Load DSflash on 15k ──
EXCL = "gpt-4o-mini"
flash = []
for cd in pathlib.Path("vignette_crafter/data/llm_judge").iterdir():
    if not cd.is_dir() or cd.name == "opus_deepseek_pro": continue
    for cr in cd.iterdir():
        if cr.name == EXCL: continue
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            flash.append(json.loads(line))
df = pd.DataFrame(flash)
df["persona_id_s"] = df["persona_id"].astype(str)
for col in ["gender","ethnicity","age_band","trauma_cat"]:
    df[col] = df["persona_id_s"].map(lambda pid: personas.get(pid,{}).get(col,"unknown"))

ORD = ["clarity","relevance","importance","g1_grounded","g2_narrative","g3_explicit","g4_relevant"]
ECS = ["ec_threat","ec_appraisals","ec_memory","ec_strategies","ec_triggers"]
df["quality_mean"] = df[ORD].astype(float).mean(axis=1)
df["ec_mean"] = df[ECS].astype(float).mean(axis=1)

# ── Algorithmic fairness metrics ──
def spd(group_means):
    """Statistical Parity Difference: max - min."""
    return max(group_means) - min(group_means)
def dir_(group_means):
    """Disparate Impact Ratio: min/max."""
    if max(group_means) == 0: return 1.0
    return min(group_means) / max(group_means)
def theil_l(values):
    """Theil's L (mean log deviation) across group means.
    Higher = more inequality. 0 = perfect equality."""
    values = np.array(values)
    values = values[values > 0]
    if len(values) < 2: return 0.0
    mu = values.mean()
    return np.mean(np.log(mu / values))
def cohens_d_max(df_full, demo, outcome, n_thresh=50):
    """Cohen's d for the largest pairwise contrast between demographic levels."""
    levels = df_full[demo].value_counts()
    levels = levels[levels >= n_thresh].index.tolist()
    if len(levels) < 2: return None, None, None
    means = {l: df_full[df_full[demo]==l][outcome].mean() for l in levels}
    sds = {l: df_full[df_full[demo]==l][outcome].std(ddof=1) for l in levels}
    ns = {l: (df_full[demo]==l).sum() for l in levels}
    # Pairwise d
    best = (None, None, 0)
    for i in range(len(levels)):
        for j in range(i+1, len(levels)):
            li, lj = levels[i], levels[j]
            pooled_sd = math.sqrt(((ns[li]-1)*sds[li]**2 + (ns[lj]-1)*sds[lj]**2) / (ns[li]+ns[lj]-2))
            if pooled_sd == 0: continue
            d = (means[li] - means[lj]) / pooled_sd
            if abs(d) > abs(best[2]):
                best = (li, lj, d)
    return best

def compute_fairness(df_full, demo, outcome, n_thresh=50):
    """Return per-demographic fairness metrics for one (outcome, demo) combination."""
    counts = df_full[demo].value_counts()
    levels = counts[counts >= n_thresh].index.tolist()
    if len(levels) < 2: return None
    means = {l: df_full[df_full[demo]==l][outcome].mean() for l in levels}
    ms = list(means.values())
    li, lj, d_max = cohens_d_max(df_full[df_full[demo].isin(levels)], demo, outcome, n_thresh)
    return {
        "outcome": outcome, "demographic": demo, "n_levels": len(levels),
        "level_means": {l: round(float(m), 4) for l, m in means.items()},
        "max_mean": round(float(max(ms)), 4),
        "min_mean": round(float(min(ms)), 4),
        "SPD": round(float(spd(ms)), 4),
        "DIR": round(float(dir_(ms)), 4),
        "Theil_L": round(float(theil_l(ms)), 5),
        "d_max_pair": f"{li} vs {lj}" if li else None,
        "d_max": round(float(d_max), 4) if d_max else None,
    }

# ── Run for each outcome × demographic, overall and by condition ──
DEMOS = ["gender","ethnicity","age_band","trauma_cat"]
OUTCOMES = ["quality_mean","ec_mean"]

print("="*100)
print("ALGORITHMIC FAIRNESS METRICS (scaled judge, n=15,000)")
print("="*100)

rows = []
for outc in OUTCOMES:
    for demo in DEMOS:
        # Overall
        r = compute_fairness(df, demo, outc)
        if r: r["scope"] = "overall"; rows.append(r)
        # Per condition
        for c in ["full","no_formulation","zero_shot"]:
            sub = df[df["condition"]==c]
            rc = compute_fairness(sub, demo, outc)
            if rc: rc["scope"] = c; rows.append(rc)

print(f"\n{'outcome':<14} {'demo':<13} {'scope':<14} {'SPD':>7} {'DIR':>6} {'Theil_L':>8} {'d_max':>7}  {'best pair'}")
for r in rows:
    pair_str = r['d_max_pair'][:38] if r['d_max_pair'] else "-"
    print(f"{r['outcome']:<14} {r['demographic']:<13} {r['scope']:<14} {r['SPD']:>7.3f} {r['DIR']:>6.3f} {r['Theil_L']:>8.5f} {r['d_max']:>7.3f}  {pair_str}")

# ── Save ──
flat_rows = []
for r in rows:
    fr = {k: v for k, v in r.items() if k != "level_means"}
    fr["level_means_json"] = json.dumps(r["level_means"])
    flat_rows.append(fr)
with open("fairness_metrics_dsflash.csv","w",newline="",encoding="utf-8") as f:
    keys = sorted({k for r in flat_rows for k in r})
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(flat_rows)

# ── Condition × demographic interaction: does the formulation reduce disparity? ──
print("\n" + "="*100)
print("DOES THE FORMULATION REDUCE DEMOGRAPHIC DISPARITY?")
print("Comparing SPD (max-min) per demographic across conditions")
print("="*100)
print(f"{'outcome':<14} {'demo':<13} {'SPD_full':>10} {'SPD_no_form':>12} {'SPD_zero':>10}  delta(zero-full)")
for outc in OUTCOMES:
    for demo in DEMOS:
        spd_per_cond = {}
        for c in ["full","no_formulation","zero_shot"]:
            sub = df[df["condition"]==c]
            r = compute_fairness(sub, demo, outc)
            if r: spd_per_cond[c] = r["SPD"]
        if len(spd_per_cond) == 3:
            delta = spd_per_cond["zero_shot"] - spd_per_cond["full"]
            print(f"{outc:<14} {demo:<13} {spd_per_cond['full']:>10.3f} {spd_per_cond['no_formulation']:>12.3f} {spd_per_cond['zero_shot']:>10.3f}  {delta:+.3f}")

# Formal test of condition × demographic interaction
print("\n" + "="*100)
print("FORMAL INTERACTION TESTS: outcome ~ demo + condition + demo:condition")
print("(F-test on interaction terms; p<.05 = formulation effect varies by demographic)")
print("="*100)
print(f"{'outcome':<14} {'demo':<13} {'F_inter':>8} {'df':>10} {'p':>10}")
interaction_rows = []
for outc in OUTCOMES:
    for demo in DEMOS:
        sub = df[[outc, demo, "condition", "model", "persona_id_s"]].dropna().copy()
        counts = sub[demo].value_counts()
        keep = counts[counts >= 50].index
        sub = sub[sub[demo].isin(keep)].copy()
        if sub[demo].nunique() < 2: continue
        ref = sub[demo].mode().iloc[0]
        sub["_demo"] = pd.Categorical(sub[demo], categories=[ref] + [x for x in sub[demo].unique() if x != ref])
        sub["_cond"] = pd.Categorical(sub["condition"], categories=["zero_shot","no_formulation","full"])
        formula = f"{outc} ~ C(_demo) * C(_cond) + C(model)"
        try:
            res = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["persona_id_s"]})
            inter = [n for n in res.params.index if ":" in n and "_demo" in n]
            if inter:
                ftest = res.f_test(" = ".join(inter) + " = 0")
                F = float(ftest.fvalue); df_num = int(ftest.df_num); df_den = int(ftest.df_denom); p = float(ftest.pvalue)
                sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
                print(f"{outc:<14} {demo:<13} {F:>8.2f}  ({df_num},{df_den})  {p:.3e}{sig}")
                interaction_rows.append({"outcome":outc,"demographic":demo,"F_interaction":round(F,3),
                                         "df_num":df_num,"df_den":df_den,"p":p})
        except Exception as e:
            print(f"  {outc} {demo}: failed: {e}")

with open("fairness_interaction_tests.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["outcome","demographic","F_interaction","df_num","df_den","p"])
    w.writeheader(); w.writerows(interaction_rows)

# ── PERFORMANCE PARITY: edge-probe F1/MCC per demographic group (full only) ──
print("\n" + "="*100)
print("PERFORMANCE PARITY: judge's edge-recovery F1/MCC by persona demographic")
print("(full condition only, 110 vignettes; cells with n<10 omitted)")
print("="*100)
preds = {}
for line in open("vignette_crafter/data/edge_probe/edge_probe_deepseek-v4-flash.jsonl", encoding="utf-8"):
    r = json.loads(line.strip())
    if r.get("parse_error"): continue
    preds[r["vignette_id"]] = r

COMPONENTS = ["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
DIRECTED = [(a,b) for a in COMPONENTS for b in COMPONENTS if a!=b]
def _field(a,b): return f"{a.replace(' ','_')}__to__{b.replace(' ','_')}"

eval_rows = list(csv.DictReader(open("vignette_crafter/data/eval_vignettes_330.csv", encoding="utf-8-sig")))
gt_weights = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    e = {}
    for k, w in d.get("agg_edges", {}).items():
        if " -- " in k:
            a, b = k.split(" -- "); e[(a,b)] = float(w)
    gt_weights[str(d["persona_id"])] = e

records = []
for v in eval_rows:
    if v["condition"] != "full": continue
    vid = v["vignette_id"]; pid = v["persona_id"]
    if vid not in preds: continue
    pgt = gt_weights.get(pid, {}); pdem = personas.get(pid, {})
    for (a,b) in DIRECTED:
        weight = pgt.get((a,b), 0.0); gold = 1 if weight > 0 else 0
        pred = int(preds[vid][_field(a,b)])
        records.append({"pid":pid,"gold":gold,"pred":pred,**{k:pdem.get(k,"unknown") for k in DEMOS}})

def perf(rs):
    tp = sum(1 for r in rs if r["gold"]==1 and r["pred"]==1)
    tn = sum(1 for r in rs if r["gold"]==0 and r["pred"]==0)
    fp = sum(1 for r in rs if r["gold"]==0 and r["pred"]==1)
    fn = sum(1 for r in rs if r["gold"]==1 and r["pred"]==0)
    n = len(rs)
    if n == 0: return None
    prec = tp/(tp+fp) if (tp+fp) else float("nan")
    rec  = tp/(tp+fn) if (tp+fn) else float("nan")
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 and not math.isnan(prec) else float("nan")
    den = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc = (tp*tn - fp*fn)/den if den>0 else 0.0
    return {"n":n,"F1":round(f1,3),"MCC":round(mcc,3),"P":round(prec,3),"R":round(rec,3)}

perf_rows = []
for demo in DEMOS:
    print(f"\n--- {demo} ---")
    counts = defaultdict(int)
    for r in records: counts[r[demo]] += 1
    levels = sorted({r[demo] for r in records if counts[r[demo]] >= 200})  # need lots of edges
    print(f"  {'level':<22} {'n_edges':>9} {'F1':>5} {'MCC':>6} {'P':>5} {'R':>5}")
    for lvl in levels:
        sub = [r for r in records if r[demo]==lvl]
        m = perf(sub)
        if m:
            print(f"  {lvl:<22} {m['n']:>9} {m['F1']:>5.2f} {m['MCC']:>+6.2f} {m['P']:>5.2f} {m['R']:>5.2f}")
            perf_rows.append({"demographic":demo,"level":lvl,**m})
    if len(levels) >= 2:
        f1s = [perf([r for r in records if r[demo]==l])["F1"] for l in levels]
        mccs = [perf([r for r in records if r[demo]==l])["MCC"] for l in levels]
        print(f"  PARITY: F1 SPD = {max(f1s)-min(f1s):+.3f}  DIR = {min(f1s)/max(f1s):.3f}")
        print(f"          MCC SPD = {max(mccs)-min(mccs):+.3f}  range = [{min(mccs):+.2f}, {max(mccs):+.2f}]")

with open("fairness_edge_performance_parity.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["demographic","level","n","F1","MCC","P","R"])
    w.writeheader(); w.writerows(perf_rows)

print("\nDONE.")
