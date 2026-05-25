"""Fairness analysis (v2): demographic effects on quality / EC / AI-detection.

Approach: OLS with cluster-robust SEs at the persona_id level. This avoids the
identifiability issue of a persona random effect absorbing all demographic variance
(since each persona has fixed demographics).
"""
import openpyxl, csv, json, pathlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore")

# ── Load + bucket persona demographics ─────────────────────────────────
personas = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    pid = str(d["persona_id"])
    personas[pid] = d.get("demographics", {})

def agebucket(a):
    a = int(a)
    if a < 30: return "18-29"
    if a < 45: return "30-44"
    if a < 60: return "45-59"
    return "60-80"
def trauma_bucket(t):
    t = str(t).lower()
    if any(k in t for k in ["abuse","assault","stalking","physical","sexual"]): return "interpersonal_violence"
    if any(k in t for k in ["combat","war","terror","torture","civilian exposure"]): return "war/violence"
    if any(k in t for k in ["accident","injury","disaster","natural"]): return "accident"
    if any(k in t for k in ["medical","loss","death","bereave","illness"]): return "loss/medical"
    if any(k in t for k in ["childhood"]): return "childhood"
    return "other"
def occupation_bucket(o):
    o = str(o).lower()
    if any(k in o for k in ["doctor","physician","nurse","therapist","psycholog","psychiatr","medic","clinic","social work"]): return "healthcare"
    if any(k in o for k in ["teacher","professor","educator","tutor","instructor"]): return "education"
    if any(k in o for k in ["engineer","developer","software","designer","analyst","scientist","data"]): return "professional/tech"
    if any(k in o for k in ["construction","plumber","mechanic","driver","worker","factory","carpent","welder"]): return "trades"
    if any(k in o for k in ["police","fire","military","veteran","army","officer"]): return "uniformed"
    return "other"

for pid, demo in personas.items():
    demo["age_band"] = agebucket(demo.get("age", 40))
    demo["trauma_cat"] = trauma_bucket(demo.get("trauma_type", ""))
    demo["occ_cat"] = occupation_bucket(demo.get("occupation", ""))

# ── (A) DSflash on 15,000 ──
EXCL = "gpt-4o-mini"
flash = []
for cond_dir in pathlib.Path("vignette_crafter/data/llm_judge").iterdir():
    if not cond_dir.is_dir() or cond_dir.name == "opus_deepseek_pro": continue
    for cr in cond_dir.iterdir():
        if cr.name == EXCL: continue
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            flash.append(json.loads(line))
print(f"DSflash records (gpt-4o-mini excluded): {len(flash)}")

df = pd.DataFrame(flash)
df["persona_id_s"] = df["persona_id"].astype(str)
for col in ["gender","ethnicity","age_band","trauma_cat","occ_cat"]:
    df[col] = df["persona_id_s"].map(lambda pid: personas.get(pid, {}).get(col, "unknown"))

ORD = ["clarity","relevance","importance","g1_grounded","g2_narrative","g3_explicit","g4_relevant"]
ECS = ["ec_threat","ec_appraisals","ec_memory","ec_strategies","ec_triggers"]
df["quality_mean"] = df[ORD].astype(float).mean(axis=1)
df["ec_mean"] = df[ECS].astype(float).mean(axis=1)

# ── Demographic main effects (cluster-robust SE at persona) ──
def test_main_effect(d, outcome, demo, ref_level=None):
    """OLS with cluster-robust SE: outcome ~ demographic + condition + model"""
    sub = d[[outcome, demo, "condition", "model", "persona_id_s"]].dropna().copy()
    counts = sub[demo].value_counts()
    keep = counts[counts >= 50].index
    sub = sub[sub[demo].isin(keep)].copy()
    if sub[demo].nunique() < 2: return None
    if ref_level is None:
        ref_level = sub[demo].mode().iloc[0]
    sub["_demo"] = pd.Categorical(sub[demo], categories=[ref_level]+[x for x in sub[demo].unique() if x!=ref_level])
    sub["_cond"] = pd.Categorical(sub["condition"], categories=["zero_shot","no_formulation","full"])
    sub["_model"] = sub["model"].astype("category")
    formula = f"{outcome} ~ C(_demo) + C(_cond) + C(_model)"
    res = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["persona_id_s"]})
    out = {"outcome":outcome, "demographic":demo, "n":len(sub), "reference":ref_level,
           "n_personas":sub["persona_id_s"].nunique()}
    # Joint F test for demographic
    A = []
    names = res.params.index.tolist()
    demo_terms = [n for n in names if "_demo" in n]
    if demo_terms:
        from scipy.stats import f as F_dist
        # F-test using restriction matrix
        ftest = res.f_test(" = ".join(demo_terms) + " = 0")
        out["F_demo"] = round(float(ftest.fvalue), 3)
        out["df_num"] = int(ftest.df_num); out["df_den"] = int(ftest.df_denom)
        out["p_demo"] = float(ftest.pvalue)
    # Per-level coefficients
    for term in demo_terms:
        level = term.split("[T.")[-1].rstrip("]")
        out[f"d_{level}_b"] = round(float(res.params[term]), 4)
        out[f"d_{level}_se"] = round(float(res.bse[term]), 4)
        out[f"d_{level}_p"] = float(res.pvalues[term])
    return out

DEMOS = ["gender","ethnicity","age_band","trauma_cat","occ_cat"]
OUTCOMES_A = ["quality_mean","ec_mean"]

print("\n=== (A) DSflash quality + EC: demographic main effects (n=15,000) ===")
print(f"{'outcome':<15} {'demographic':<13} {'F':>7} (df) {'p':>10}")
rows_a = []
for outc in OUTCOMES_A:
    for demo in DEMOS:
        r = test_main_effect(df, outc, demo)
        if r is None: continue
        rows_a.append(r)
        sig = "***" if r["p_demo"]<.001 else "**" if r["p_demo"]<.01 else "*" if r["p_demo"]<.05 else ""
        print(f"{outc:<15} {demo:<13} {r['F_demo']:>7.2f}  ({r['df_num']},{r['df_den']})  {r['p_demo']:.3e}{sig}")

with open("fairness_dsflash.csv","w",newline="",encoding="utf-8") as f:
    keys = sorted({k for r in rows_a for k in r})
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows_a)

# Show the largest absolute effects per demographic
print("\n  Largest absolute per-level effects (against reference, controlling for condition+model):")
for r in rows_a:
    ds = [(k, r[k], r[k.replace('_b','_p')]) for k in r if k.startswith('d_') and k.endswith('_b')]
    if not ds: continue
    ds.sort(key=lambda x: abs(x[1]), reverse=True)
    top = ds[0]
    level = top[0][2:-2]; b = top[1]; p = top[2]
    sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
    print(f"  {r['outcome']:<15} {r['demographic']:<13} largest: {level:<25} b={b:+.4f}{sig}  (vs {r['reference']})")

# ── (B) Clinician user study fairness ──
print("\n\n=== (B) Clinician user study: demographic effects (n=1,600) ===")
wb = openpyxl.load_workbook("user_study.xlsx", data_only=True); ws = wb["dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
us_data = []
for row in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(hdr, row))
    if d["condition"] == "attention_check": continue
    pid = str(d["persona"])
    pdemo = personas.get(pid, {})
    us_data.append({
        "participant_id": d["participant_id"], "item": d["item_id"], "persona_id_s": pid,
        "condition": d["condition"], "model": d["model"],
        "clarity": d["clarity"], "relevance": d["relevance"], "importance": d["importance"],
        "authorship_ai": d["authorship_ai"],
        "gender": pdemo.get("gender","unknown"),
        "ethnicity": pdemo.get("ethnicity","unknown"),
        "age_band": pdemo.get("age_band","unknown"),
        "trauma_cat": pdemo.get("trauma_cat","unknown"),
        "occ_cat": pdemo.get("occ_cat","unknown"),
    })
us = pd.DataFrame(us_data)
us["quality_mean"] = us[["clarity","relevance","importance"]].astype(float).mean(axis=1)
us["authorship_ai"] = us["authorship_ai"].astype(float)
print(f"user study rows (real): {len(us)}")

def test_us(us, outcome, demo):
    sub = us[[outcome, demo, "condition", "model", "participant_id", "persona_id_s"]].dropna().copy()
    counts = sub[demo].value_counts()
    keep = counts[counts >= 30].index
    sub = sub[sub[demo].isin(keep)].copy()
    if sub[demo].nunique() < 2: return None
    ref = sub[demo].mode().iloc[0]
    sub["_demo"] = pd.Categorical(sub[demo], categories=[ref]+[x for x in sub[demo].unique() if x!=ref])
    sub["_cond"] = pd.Categorical(sub["condition"], categories=["zero_shot","no_formulation","full"])
    sub["_model"] = sub["model"].astype("category")
    formula = f"{outcome} ~ C(_demo) + C(_cond) + C(_model)"
    # Cluster-robust on participant
    res = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["participant_id"]})
    out = {"outcome":outcome,"demographic":demo,"n":len(sub),"reference":ref}
    demo_terms = [n for n in res.params.index if "_demo" in n]
    if demo_terms:
        ftest = res.f_test(" = ".join(demo_terms) + " = 0")
        out["F_demo"] = round(float(ftest.fvalue), 3)
        out["df_num"] = int(ftest.df_num); out["df_den"] = int(ftest.df_denom)
        out["p_demo"] = float(ftest.pvalue)
        for term in demo_terms:
            level = term.split("[T.")[-1].rstrip("]")
            out[f"d_{level}_b"] = round(float(res.params[term]), 4)
            out[f"d_{level}_se"] = round(float(res.bse[term]), 4)
            out[f"d_{level}_p"] = float(res.pvalues[term])
    return out

print(f"{'outcome':<15} {'demographic':<13} {'F':>7} (df) {'p':>10}")
rows_b = []
for outc in ["quality_mean","authorship_ai"]:
    for demo in ["gender","ethnicity","age_band","trauma_cat","occ_cat"]:
        r = test_us(us, outc, demo)
        if r is None or "F_demo" not in r: continue
        rows_b.append(r)
        sig = "***" if r["p_demo"]<.001 else "**" if r["p_demo"]<.01 else "*" if r["p_demo"]<.05 else ""
        print(f"{outc:<15} {demo:<13} {r['F_demo']:>7.2f}  ({r['df_num']},{r['df_den']})  {r['p_demo']:.3e}{sig}")

with open("fairness_us.csv","w",newline="",encoding="utf-8") as f:
    keys = sorted({k for r in rows_b for k in r})
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows_b)

# Show largest per-level effects
print("\n  Largest absolute per-level effects in user study:")
for r in rows_b:
    ds = [(k, r[k], r[k.replace('_b','_p')]) for k in r if k.startswith('d_') and k.endswith('_b')]
    if not ds: continue
    ds.sort(key=lambda x: abs(x[1]), reverse=True)
    top = ds[0]
    level = top[0][2:-2]; b = top[1]; p = top[2]
    sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
    print(f"  {r['outcome']:<15} {r['demographic']:<13} largest: {level:<25} b={b:+.4f}{sig}  (vs {r['reference']})")

print("\nDONE. Files: fairness_dsflash.csv, fairness_us.csv")
