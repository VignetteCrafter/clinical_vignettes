"""Mixed-effects analysis of the user study.

For ordinal 1-3 outcomes (clarity, relevance, importance):
    Linear mixed model with random intercepts for participant and persona×model item.
    Coding: zero_shot is reference; "C_full" and "C_noform" are dummies.

For binary outcome (authorship_ai):
    GEE logistic with exchangeable correlation, cluster = participant.
    Plus a linear probability model with random effects for comparison.

Additional contrasts: full vs no_formulation, no_formulation vs zero_shot
(computed by re-fitting with rotated reference levels).
"""
import openpyxl, csv, pathlib, math
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM

# Load
wb = openpyxl.load_workbook("user_study.xlsx", data_only=True); ws = wb["dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
rows = [dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)]
df = pd.DataFrame([r for r in rows if r["condition"] != "attention_check"])
for c in ["clarity","relevance","importance","authorship_ai"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["item"] = df["persona"].astype(str) + "_" + df["model"].astype(str) + "_" + df["condition"].astype(str)
df["model_category"] = df["model_category"].fillna("Unknown")
print(f"n rows: {len(df)} | participants: {df['participant_id'].nunique()} | items: {df['item'].nunique()}")
print(f"condition coding: {df['condition'].value_counts().to_dict()}")

OUT = []

def fit_lmm(df, outcome, ref, label):
    """Fit linear mixed model with random intercepts for participant and item.
       Returns dict with coefficients for the two condition dummies vs ref."""
    d = df[[outcome,"condition","participant_id","item"]].dropna().copy()
    # Dummy-code condition with `ref` as baseline
    d["C_a"] = 0; d["C_b"] = 0
    others = [c for c in ["full","no_formulation","zero_shot"] if c != ref]
    d["C_a"] = (d["condition"] == others[0]).astype(int)
    d["C_b"] = (d["condition"] == others[1]).astype(int)
    # Crossed random effects: use participant_id as group and item as variance component
    # statsmodels MixedLM supports only one grouping factor, so we use participant as group
    # and add a variance component for item via vc_formula
    md = MixedLM.from_formula(
        f"{outcome} ~ C_a + C_b",
        groups="participant_id",
        re_formula="~1",
        vc_formula={"item": "0 + C(item)"},
        data=d,
    )
    res = md.fit(method="lbfgs", reml=True)
    fe = res.fe_params
    bse = res.bse_fe
    pv = res.pvalues[fe.index]
    ci = res.conf_int().loc[fe.index]
    out = {"outcome": outcome, "reference": ref, "n_obs": len(d),
           "n_participants": d["participant_id"].nunique(), "n_items": d["item"].nunique()}
    out["intercept"] = round(float(fe["Intercept"]), 4)
    out["sigma_resid"] = round(float(np.sqrt(res.scale)), 4)
    # Random effect SDs
    try:
        out["sd_participant"] = round(float(np.sqrt(res.cov_re.iloc[0,0])), 4)
    except: pass
    # Two contrasts
    for tag, other in zip(["a","b"], others):
        b = float(fe[f"C_{tag}"]); s = float(bse[f"C_{tag}"]); p = float(pv[f"C_{tag}"])
        lo = float(ci.loc[f"C_{tag}", 0]); hi = float(ci.loc[f"C_{tag}", 1])
        out[f"{other}_vs_{ref}_b"] = round(b, 4)
        out[f"{other}_vs_{ref}_se"] = round(s, 4)
        out[f"{other}_vs_{ref}_t"] = round(b/s if s>0 else float('nan'), 3)
        out[f"{other}_vs_{ref}_p"] = p
        out[f"{other}_vs_{ref}_ci_lo"] = round(lo, 4)
        out[f"{other}_vs_{ref}_ci_hi"] = round(hi, 4)
    return out, res

# ── Linear mixed models for the three quality metrics ──
print("\n" + "="*90)
print("LINEAR MIXED MODELS (random intercept: participant; variance component: item)")
print("Reference = zero_shot; fixed effects = condition (no_formulation, full)")
print("="*90)
for outcome in ["clarity","relevance","importance"]:
    try:
        r, res = fit_lmm(df, outcome, ref="zero_shot", label=outcome)
        print(f"\n--- {outcome} ---")
        print(f"  intercept (zero_shot mean): {r['intercept']:.3f}  resid_sd={r['sigma_resid']:.3f}  participant_sd={r.get('sd_participant','?')}")
        for k,v in r.items():
            if "_vs_" in k and k.endswith("_b"):
                base = k[:-2]
                b,se,t = r[base+"_b"], r[base+"_se"], r[base+"_t"]
                p = r[base+"_p"]; lo,hi = r[base+"_ci_lo"], r[base+"_ci_hi"]
                sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
                print(f"  {base:<32} b={b:+.3f} (SE={se:.3f}), 95%CI=[{lo:+.3f},{hi:+.3f}], t={t:+.2f}, p={p:.2e}{sig}")
        OUT.append(r)
    except Exception as e:
        print(f"  failed for {outcome}: {e}")

# Also fit with no_formulation as reference to get the full vs no_formulation contrast directly
print("\n--- Same models, reference = no_formulation (for full vs no_form contrast) ---")
for outcome in ["clarity","relevance","importance"]:
    try:
        r, _ = fit_lmm(df, outcome, ref="no_formulation", label=outcome)
        for k in r:
            if "full_vs_no_formulation" in k and k.endswith("_b"):
                b,se,t = r["full_vs_no_formulation_b"], r["full_vs_no_formulation_se"], r["full_vs_no_formulation_t"]
                p = r["full_vs_no_formulation_p"]; lo,hi = r["full_vs_no_formulation_ci_lo"], r["full_vs_no_formulation_ci_hi"]
                sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
                print(f"  {outcome:<14} full_vs_no_formulation  b={b:+.3f} (SE={se:.3f}), 95%CI=[{lo:+.3f},{hi:+.3f}], t={t:+.2f}, p={p:.2e}{sig}")
        OUT.append(r)
    except Exception as e:
        print(f"  failed for {outcome} (ref no_form): {e}")

# ── GEE logistic for authorship_ai (binary, clustered on participant) ──
print("\n" + "="*90)
print("GEE LOGISTIC for authorship_ai (cluster = participant, exchangeable correlation)")
print("="*90)
for ref in ["zero_shot","no_formulation","full"]:
    d = df[["authorship_ai","condition","participant_id"]].dropna().copy()
    others = [c for c in ["full","no_formulation","zero_shot"] if c != ref]
    d["C_a"] = (d["condition"] == others[0]).astype(int)
    d["C_b"] = (d["condition"] == others[1]).astype(int)
    fam = sm.families.Binomial()
    md = sm.GEE.from_formula("authorship_ai ~ C_a + C_b", "participant_id", data=d, family=fam, cov_struct=sm.cov_struct.Exchangeable())
    res = md.fit()
    print(f"\n--- ref = {ref} ---")
    print(f"  intercept (logit): {res.params['Intercept']:.3f}  ->  P({ref}=AI) = {1/(1+np.exp(-res.params['Intercept'])):.3f}")
    out = {"outcome":"authorship_ai_logit","reference":ref,"n_obs":len(d),
           "intercept_logit": round(float(res.params['Intercept']),4),
           "intercept_p": round(float(1/(1+np.exp(-res.params['Intercept']))),4)}
    for tag, other in zip(["a","b"], others):
        b = float(res.params[f"C_{tag}"]); s = float(res.bse[f"C_{tag}"])
        z = b/s; p = 2*(1 - 0.5*(1+math.erf(abs(z)/math.sqrt(2))))
        OR = math.exp(b); OR_lo = math.exp(b - 1.96*s); OR_hi = math.exp(b + 1.96*s)
        sig = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
        print(f"  {other}_vs_{ref}  b={b:+.3f} (SE={s:.3f}), OR={OR:.3f} [{OR_lo:.3f}, {OR_hi:.3f}], z={z:+.2f}, p={p:.2e}{sig}")
        out[f"{other}_vs_{ref}_b"] = round(b,4)
        out[f"{other}_vs_{ref}_se"] = round(s,4)
        out[f"{other}_vs_{ref}_OR"] = round(OR,4)
        out[f"{other}_vs_{ref}_OR_lo"] = round(OR_lo,4)
        out[f"{other}_vs_{ref}_OR_hi"] = round(OR_hi,4)
        out[f"{other}_vs_{ref}_z"] = round(z,3)
        out[f"{other}_vs_{ref}_p"] = p
    OUT.append(out)

# ── Save full mixed-effects results ──
all_keys = set()
for r in OUT: all_keys |= set(r.keys())
priority = ["outcome","reference","n_obs","n_participants","n_items","intercept","intercept_logit","intercept_p","sigma_resid","sd_participant"]
ordered_keys = [k for k in priority if k in all_keys] + sorted([k for k in all_keys if k not in priority])
with open("us_mixed_effects_results.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=ordered_keys); w.writeheader(); w.writerows(OUT)
print("\nwrote us_mixed_effects_results.csv")
