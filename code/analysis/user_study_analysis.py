"""Comprehensive analysis of the user_study.xlsx dataset.
Outputs CSVs and figures to overleaf/figures/results/.
"""
import openpyxl, csv, pathlib, math
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Load ──
wb = openpyxl.load_workbook("user_study.xlsx", data_only=True); ws = wb["dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
all_rows = [dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)]

attn = [r for r in all_rows if r["condition"] == "attention_check"]
real = [r for r in all_rows if r["condition"] != "attention_check"]
print(f"real ratings: {len(real)} | attention checks: {len(attn)}")

# Clean numeric columns
def numify(r, cols):
    for c in cols:
        v = r[c]
        r[c] = int(v) if v is not None else None
for r in real:
    numify(r, ["clarity","relevance","importance","authorship_ai"])
    try: r["rt_ms"] = int(r["rt_ms"]) if r["rt_ms"] is not None else None
    except: r["rt_ms"] = None

CONDS = ["full","no_formulation","zero_shot"]
MODELS_ORDER = ["claude-haiku-4-5","claude-sonnet-4-6","deepseek-chat","deepseek-reasoner",
                "gemini-2.5-flash","gemini-2.5-pro","gpt-4o-mini","gpt-5.4","gpt-5.4-mini",
                "qwen2.5-32b","qwen3.6-35b"]

# ── 1) Descriptive means per condition (overall) ──
print("\n=== 1) MEAN RATINGS BY CONDITION (overall) ===")
print(f"{'metric':<16} {'full':>12} {'no_formul.':>12} {'zero_shot':>12}")
desc_overall = []
for metric in ["clarity","relevance","importance","authorship_ai"]:
    row = {"metric": metric}
    cells = []
    for c in CONDS:
        vals = [r[metric] for r in real if r["condition"] == c and r[metric] is not None]
        m, sd, n = np.mean(vals), np.std(vals, ddof=1), len(vals)
        row[c] = round(float(m), 4); row[f"{c}_sd"] = round(float(sd), 4); row[f"{c}_n"] = n
        cells.append(f"{m:.3f}±{sd:.2f} (n={n})")
    print(f"{metric:<16} " + " ".join(f"{x:>12}" for x in cells))
    desc_overall.append(row)
with open("us_desc_by_condition.csv","w",newline="",encoding="utf-8") as f:
    cols = ["metric"] + [k for c in CONDS for k in (c, f"{c}_sd", f"{c}_n")]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(desc_overall)

# ── 2) Mean by (model × condition) ──
print("\n=== 2) MEAN BY MODEL × CONDITION (real ratings) ===")
model_cond_rows = []
for m in MODELS_ORDER:
    for c in CONDS:
        sub = [r for r in real if r["model"]==m and r["condition"]==c]
        row = {"model": m, "condition": c, "n": len(sub)}
        for metric in ["clarity","relevance","importance","authorship_ai"]:
            vals = [r[metric] for r in sub if r[metric] is not None]
            row[metric] = round(float(np.mean(vals)), 4) if vals else None
            row[f"{metric}_sd"] = round(float(np.std(vals, ddof=1)), 4) if len(vals)>1 else None
        model_cond_rows.append(row)
with open("us_means_by_model_condition.csv","w",newline="",encoding="utf-8") as f:
    cols = ["model","condition","n","clarity","clarity_sd","relevance","relevance_sd",
            "importance","importance_sd","authorship_ai","authorship_ai_sd"]
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(model_cond_rows)

# ── 3) Condition contrast tests ──
# Use participant as the unit (mixed-effects via paired t on per-participant means)
print("\n=== 3) CONDITION CONTRAST TESTS (paired per participant) ===")
print("Each participant sees multiple conditions; compute their mean per condition, then paired t.")
participants = sorted({r["participant_id"] for r in real})
test_rows = []
for metric in ["clarity","relevance","importance","authorship_ai"]:
    # Per-participant means per condition
    pm = {pid: {} for pid in participants}
    for r in real:
        if r[metric] is None: continue
        pid = r["participant_id"]; c = r["condition"]
        pm[pid].setdefault(c, []).append(r[metric])
    for pid in participants:
        for c in CONDS:
            pm[pid][c] = np.mean(pm[pid][c]) if c in pm[pid] else np.nan
    # Pairwise paired t
    for c1, c2 in [("full","no_formulation"),("full","zero_shot"),("no_formulation","zero_shot")]:
        a = []; b = []
        for pid in participants:
            v1, v2 = pm[pid][c1], pm[pid][c2]
            if not (np.isnan(v1) or np.isnan(v2)):
                a.append(v1); b.append(v2)
        a = np.array(a); b = np.array(b); diff = a - b
        if len(diff) < 2: continue
        t, p = stats.ttest_rel(a, b)
        se = diff.std(ddof=1)/np.sqrt(len(diff))
        tcrit = stats.t.ppf(0.975, df=len(diff)-1)
        ci_lo = diff.mean() - tcrit*se; ci_hi = diff.mean() + tcrit*se
        dz = diff.mean()/diff.std(ddof=1) if diff.std(ddof=1)>0 else 0.0
        p_bonf = min(1.0, p*3)
        row = {"metric": metric, "comparison": f"{c1} vs {c2}", "n_participants": len(diff),
               "mean_diff": round(float(diff.mean()),4),
               "ci_lo": round(float(ci_lo),4), "ci_hi": round(float(ci_hi),4),
               "t": round(float(t),3), "p": float(p), "p_bonf": float(p_bonf),
               "cohen_dz": round(float(dz),3)}
        test_rows.append(row)
        sig = "***" if p_bonf<.001 else "**" if p_bonf<.01 else "*" if p_bonf<.05 else ""
        print(f"  {metric:<18} {c1:<14} vs {c2:<14}  d={diff.mean():+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]  t={t:+.2f}  p_bonf={p_bonf:.4f}{sig}  dz={dz:+.2f}  n={len(diff)}")

# Omnibus RM-ANOVA per metric
print("\nOmnibus RM-ANOVA per metric (only participants with all 3 conditions):")
omnibus_rows = []
for metric in ["clarity","relevance","importance","authorship_ai"]:
    pm = {pid: {} for pid in participants}
    for r in real:
        if r[metric] is None: continue
        pm[r["participant_id"]].setdefault(r["condition"], []).append(r[metric])
    mat = []
    for pid in participants:
        if all(c in pm[pid] for c in CONDS):
            mat.append([np.mean(pm[pid][c]) for c in CONDS])
    mat = np.array(mat); n,k = mat.shape
    grand = mat.mean(); cm = mat.mean(0); sm = mat.mean(1)
    SS_within = ((mat - sm[:,None])**2).sum()
    SS_cond = n*((cm-grand)**2).sum()
    SS_error = SS_within - SS_cond
    dfc = k-1; dfe = (n-1)*(k-1)
    F = (SS_cond/dfc)/(SS_error/dfe) if SS_error>0 else np.nan
    p = stats.f.sf(F, dfc, dfe) if not np.isnan(F) else np.nan
    omnibus_rows.append({"metric": metric, "n_participants": n, "F": round(float(F),3),
                         "df_cond": dfc, "df_error": dfe, "p": float(p)})
    print(f"  {metric:<18} F({dfc},{dfe})={F:.2f}, p={p:.2e}, n={n}")

with open("us_condition_tests.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["metric","comparison","n_participants","mean_diff","ci_lo","ci_hi","t","p","p_bonf","cohen_dz"])
    w.writeheader(); w.writerows(test_rows)
with open("us_omnibus_anova.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["metric","n_participants","F","df_cond","df_error","p"])
    w.writeheader(); w.writerows(omnibus_rows)

# ── 4) AI detection rate by model and condition ──
print("\n=== 4) AI DETECTION RATE BY MODEL × CONDITION ===")
print(f"{'model':<22} " + " ".join(f"{c:>12}" for c in CONDS))
ai_by_mc = []
for m in MODELS_ORDER:
    line = f"{m:<22}"
    for c in CONDS:
        sub = [r for r in real if r["model"]==m and r["condition"]==c]
        if sub:
            rate = np.mean([r["authorship_ai"] for r in sub])
            n = len(sub)
            line += f" {rate:>5.2f} (n={n:>3})"
            ai_by_mc.append({"model":m,"condition":c,"n":n,"ai_rate":round(float(rate),4)})
        else: line += "    --      "
    print(line)
with open("us_ai_detection_by_model_condition.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["model","condition","n","ai_rate"]); w.writeheader(); w.writerows(ai_by_mc)

# ── 5) Per-model ranking: mean ratings across all conditions (real) ──
print("\n=== 5) MODEL RANKINGS (mean across conditions) ===")
print(f"{'model':<22} {'clarity':>9} {'relevance':>10} {'importance':>11} {'AI rate':>9}  {'n':>5}")
for m in MODELS_ORDER:
    sub = [r for r in real if r["model"]==m]
    n = len(sub)
    means = {k: np.mean([r[k] for r in sub if r[k] is not None]) for k in ["clarity","relevance","importance","authorship_ai"]}
    print(f"{m:<22} {means['clarity']:>9.3f} {means['relevance']:>10.3f} {means['importance']:>11.3f} {means['authorship_ai']:>9.3f}  {n:>5}")

# ── 6) Reaction time ──
print("\n=== 6) REACTION TIME (rt_ms) BY CONDITION ===")
print(f"{'cond':<16} {'median':>10} {'mean':>10} {'sd':>10}  {'n':>5}")
for c in CONDS:
    rts = [r["rt_ms"] for r in real if r["condition"]==c and r["rt_ms"]]
    print(f"{c:<16} {np.median(rts):>10.0f} {np.mean(rts):>10.0f} {np.std(rts, ddof=1):>10.0f}  {len(rts):>5}")

# ── 7) Compare with R1/R2 expert + LLM judges on same items (where possible) ──
# Each item in user study has (persona, model, condition). The 330 eval set also has these tuples.
# Load the v3 file and DSflash to compare.
print("\n=== 7) CROSS-VALIDATION: user study clinicians vs R1/R2/Opus/DSpro/DSflash on same vignettes ===")
import json
wb2 = openpyxl.load_workbook("human_raters_final_v3.xlsx", data_only=True); ws2 = wb2["Dataset"]
hdr2 = [c.value for c in next(ws2.iter_rows(max_row=1))]
expert = {}  # (persona, model, condition) -> {R1,R2,Clarity,Relevance,Importance}
for row in ws2.iter_rows(min_row=2, values_only=True):
    d = dict(zip(hdr2, row))
    k = (str(d["persona_id"]), d["model"], d["condition"])
    expert[k] = d

# Load LLM judges
jr = pathlib.Path("vignette_crafter/data/llm_judge")
judges = {"Opus":{}, "DSpro":{}, "DSflash":{}}
for jn, fn in [("Opus","llm_judge_claude-opus-4-5.csv"),("DSpro","llm_judge_deepseek-v4-pro.csv")]:
    for r in csv.DictReader(open(jr/"opus_deepseek_pro"/fn, encoding="utf-8")):
        judges[jn][(str(r["persona_id"]), r["model"], r["condition"])] = r
flash = {}
for cd in jr.iterdir():
    if not cd.is_dir() or cd.name == "opus_deepseek_pro": continue
    for cr in cd.iterdir():
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            jrec = json.loads(line)
            judges["DSflash"][(str(jrec["persona_id"]), jrec["model"], jrec["condition"])] = jrec

# For each (persona, model, condition) in the user study, compute clinician mean and pair with experts/judges
overlap_records = []
for v_key in set((str(r["persona"]), r["model"], r["condition"]) for r in real):
    sub = [r for r in real if (str(r["persona"]), r["model"], r["condition"]) == v_key]
    n_clin = len(sub)
    clin = {k: np.mean([r[k] for r in sub if r[k] is not None]) for k in ["clarity","relevance","importance"]}
    e = expert.get(v_key)
    op = judges["Opus"].get(v_key); dp = judges["DSpro"].get(v_key); df = judges["DSflash"].get(v_key)
    rec = {"persona":v_key[0], "model":v_key[1], "condition":v_key[2], "n_clin":n_clin,
           **{f"clin_{k}": round(float(v),3) for k,v in clin.items()}}
    if e:
        for metric, hcol in [("clarity","Clarity"),("relevance","Relevance"),("importance","Importance")]:
            r1v = e.get(f"R1_{hcol}"); r2v = e.get(f"R2_{hcol}")
            if r1v is not None and r2v is not None:
                rec[f"exp_{metric}"] = round((int(r1v)+int(r2v))/2, 3)
    for jname, jrec in [("opus",op),("dspro",dp),("dsflash",df)]:
        if jrec:
            for metric in ["clarity","relevance","importance"]:
                rec[f"{jname}_{metric}"] = int(jrec[metric])
    overlap_records.append(rec)

# Save raw overlap
with open("us_overlap_with_experts_judges.csv","w",newline="",encoding="utf-8") as f:
    keys = sorted({k for r in overlap_records for k in r})
    pri = ["persona","model","condition","n_clin"]; rest = [k for k in keys if k not in pri]
    w = csv.DictWriter(f, fieldnames=pri+rest); w.writeheader(); w.writerows(overlap_records)

# Correlations clinician vs expert vs judges, per metric, ALL conditions and per condition
print(f"\nPearson correlations of clinician mean rating vs other raters (per metric, OVERALL):")
print(f"{'metric':<14} {'vs Expert':>12} {'vs Opus':>10} {'vs DSpro':>10} {'vs Flash':>10}")
corr_rows = []
for metric in ["clarity","relevance","importance"]:
    line = f"{metric:<14}"
    row = {"metric": metric, "scope":"OVERALL"}
    for other in ["exp","opus","dspro","dsflash"]:
        xs=[]; ys=[]
        for rec in overlap_records:
            if f"clin_{metric}" in rec and f"{other}_{metric}" in rec:
                xs.append(rec[f"clin_{metric}"]); ys.append(rec[f"{other}_{metric}"])
        if len(xs)>=3:
            r, p = stats.pearsonr(xs, ys)
            line += f" {r:>+12.3f}" if other=="exp" else f" {r:>+10.3f}"
            row[f"r_vs_{other}"] = round(float(r),3); row[f"p_vs_{other}"] = float(p); row[f"n_vs_{other}"] = len(xs)
    print(line)
    corr_rows.append(row)

# Per condition
print(f"\nPearson correlations PER CONDITION:")
for cond in CONDS:
    print(f"  {cond}:")
    for metric in ["clarity","relevance","importance"]:
        line = f"    {metric:<14}"
        row = {"metric": metric, "scope": cond}
        for other in ["exp","opus","dspro","dsflash"]:
            xs=[]; ys=[]
            for rec in overlap_records:
                if rec["condition"] != cond: continue
                if f"clin_{metric}" in rec and f"{other}_{metric}" in rec:
                    xs.append(rec[f"clin_{metric}"]); ys.append(rec[f"{other}_{metric}"])
            if len(xs)>=3:
                r, p = stats.pearsonr(xs, ys)
                line += f" {other}={r:+.2f}"
                row[f"r_vs_{other}"] = round(float(r),3); row[f"p_vs_{other}"] = float(p); row[f"n_vs_{other}"] = len(xs)
        print(line)
        corr_rows.append(row)

with open("us_correlations_with_experts_judges.csv","w",newline="",encoding="utf-8") as f:
    keys = sorted({k for r in corr_rows for k in r})
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(corr_rows)

# ── FIGURES ──
# Fig 1: AI detection rate by condition × model
fig, ax = plt.subplots(figsize=(11, 5.0))
x = np.arange(len(MODELS_ORDER)); width = 0.27
cond_colors = {"full":"#2E86AB","no_formulation":"#F18F01","zero_shot":"#C73E1D"}
cond_lbl = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}
for i, c in enumerate(CONDS):
    vals = []
    for m in MODELS_ORDER:
        sub = [r for r in real if r["model"]==m and r["condition"]==c]
        vals.append(np.mean([r["authorship_ai"] for r in sub]) if sub else 0)
    ax.bar(x+(i-1)*width, vals, width, label=cond_lbl[c], color=cond_colors[c], edgecolor="black", linewidth=0.4)
ax.set_xticks(x); ax.set_xticklabels(MODELS_ORDER, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("P(clinician guesses ``AI'')", fontsize=11); ax.set_ylim(0, 1.0)
ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.6, alpha=0.7)
ax.text(len(MODELS_ORDER)-0.3, 0.52, "chance", fontsize=8, color="grey")
ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
ax.set_title("Clinician AI detection rate by model and condition (lower = better deception)", fontsize=10)
plt.tight_layout()
fp = FIG_DIR/"us_ai_detection_by_model_condition.pdf"
plt.savefig(fp, bbox_inches="tight"); plt.close()
print(f"\nsaved {fp}")

# Fig 2: Clinician mean ratings by condition
fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
for ax, metric in zip(axes, ["clarity","relevance","importance"]):
    means = []; errs = []
    for c in CONDS:
        vals = [r[metric] for r in real if r["condition"]==c and r[metric] is not None]
        means.append(np.mean(vals)); errs.append(np.std(vals, ddof=1)/np.sqrt(len(vals)))
    ax.bar(range(len(CONDS)), means, yerr=errs, color=[cond_colors[c] for c in CONDS],
           edgecolor="black", linewidth=0.4, error_kw={"linewidth":0.8,"capsize":3})
    ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([cond_lbl[c] for c in CONDS], rotation=20, ha="right", fontsize=9)
    ax.set_title(metric.capitalize(), fontsize=10); ax.set_ylim(1, 3); ax.set_ylabel("Mean rating (1–3)" if metric=="clarity" else "")
plt.tight_layout()
fp = FIG_DIR/"us_ratings_by_condition.pdf"
plt.savefig(fp, bbox_inches="tight"); plt.close()
print(f"saved {fp}")

print("\nDONE.")
