"""Comprehensive inter-rater analysis for v2 file:
- Pairwise + multi-rater Gwet AC across R1, R2, Opus, DSpro, DSflash
- Mean ratings + paired-condition tests (t, p, CI, d)
- Figures saved to overleaf/figures
"""
import openpyxl, csv, json, pathlib
from collections import defaultdict, Counter
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)

HUMAN_TO_JUDGE = {
    "Clarity":("clarity","ordinal"),"Relevance":("relevance","ordinal"),
    "Importance":("importance","ordinal"),"g1_grounded":("g1_grounded","ordinal"),
    "g2_narrative":("g2_narrative","ordinal"),"g3_explicit":("g3_explicit","ordinal"),
    "g4_relevant_only":("g4_relevant","ordinal"),
    "dsm_A_trauma":("dsm_a","binary"),"dsm_B_intrusion":("dsm_b","binary"),
    "dsm_C_avoidance":("dsm_c","binary"),"dsm_D_negcog":("dsm_d","binary"),
    "dsm_E_hyperarousal":("dsm_e","binary"),"dsm_G_impairment":("dsm_g","binary"),
    "ec_current_threat":("ec_threat","binary"),"ec_neg_appraisals":("ec_appraisals","binary"),
    "ec_trauma_memory":("ec_memory","binary"),"ec_maladaptive":("ec_strategies","binary"),
    "ec_triggers":("ec_triggers","binary"),
}
LABEL = {"Clarity":"Clarity","Relevance":"Relevance","Importance":"Importance",
         "g1_grounded":"Grounded","g2_narrative":"Narrative","g3_explicit":"Explicit",
         "g4_relevant_only":"Focused","dsm_A_trauma":"DSM-A","dsm_B_intrusion":"DSM-B",
         "dsm_C_avoidance":"DSM-C","dsm_D_negcog":"DSM-D","dsm_E_hyperarousal":"DSM-E",
         "dsm_G_impairment":"DSM-G","ec_current_threat":"Threat","ec_neg_appraisals":"Appraisals",
         "ec_trauma_memory":"Memory","ec_maladaptive":"Strategies","ec_triggers":"Triggers"}

# ── Load humans ────────────────────────────────────────────────────────────
wb = openpyxl.load_workbook("human_raters_final_v2.xlsx", data_only=True)
ws = wb["Mapped_scores"]
header = [c.value for c in next(ws.iter_rows(max_row=1))]
ratings = defaultdict(dict)
vid_meta = {}
for row in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(header, row))
    vid = d["vignette_id"]
    vid_meta[vid] = (str(d["persona_id"]), d["model"], d["condition"])
    for hdim in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            key = f"{r}_{hdim}"
            if d.get(key) is not None:
                ratings[(vid, hdim)][r] = int(d[key])

# ── Load LLM judges ────────────────────────────────────────────────────────
jr = pathlib.Path("vignette_crafter/data/llm_judge")
judges = {"Opus":{}, "DSpro":{}, "DSflash":{}}
for jn, fn in [("Opus","llm_judge_claude-opus-4-5.csv"),("DSpro","llm_judge_deepseek-v4-pro.csv")]:
    for r in csv.DictReader(open(jr/"opus_deepseek_pro"/fn, encoding="utf-8")):
        judges[jn][r["vignette_id"]] = r
flash = {}
for cd in jr.iterdir():
    if not cd.is_dir() or cd.name=="opus_deepseek_pro": continue
    for cr in cd.iterdir():
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            r = json.loads(line); flash[(str(r["persona_id"]),r["model"],r["condition"])] = r
for r in csv.DictReader(open("vignette_crafter/data/eval_vignettes_330.csv", encoding="utf-8-sig")):
    k=(r["persona_id"],r["model"],r["condition"])
    if k in flash: judges["DSflash"][r["vignette_id"]] = flash[k]
for jn in ("Opus","DSpro","DSflash"):
    for vid, jrow in judges[jn].items():
        for hdim,(jdim,_) in HUMAN_TO_JUDGE.items():
            v = jrow.get(jdim)
            if v in (None,""): continue
            ratings[(vid,hdim)][jn] = int(v)

raters = ["R1","R2","Opus","DSpro","DSflash"]
conds = ["full","no_formulation","zero_shot"]
vids = sorted(vid_meta)
print(f"Loaded {len(vids)} vignettes")

# ── Gwet AC1/AC2 implementations ──────────────────────────────────────────
def ac1(pairs):
    n=len(pairs)
    if n==0: return None
    po=sum(1 for a,b in pairs if a==b)/n
    p1=sum(a for a,_ in pairs)/n; p2=sum(b for _,b in pairs)/n
    pi=(p1+p2)/2; pe=2*pi*(1-pi)
    return (po-pe)/(1-pe) if pe<1 else 1.0

def ac2(pairs, cats=(1,2,3)):
    n=len(pairs); q=len(cats)
    if n==0: return None
    w={(k,l):1-((k-l)/(q-1))**2 for k in cats for l in cats}
    po=sum(w[(a,b)] for a,b in pairs)/n
    pi={c:((sum(1 for a,_ in pairs if a==c)/n)+(sum(1 for _,b in pairs if b==c)/n))/2 for c in cats}
    T_w=sum(w.values())/q
    pe=T_w*sum(pi[c]*(1-pi[c]) for c in cats)/(q-1)
    return (po-pe)/(1-pe) if pe<1 else 1.0

def multi_ac(rps, cats, weighted=False):
    q=len(cats)
    if weighted:
        w={(k,l):1-((k-l)/(q-1))**2 for k in cats for l in cats}
    else:
        w={(k,l):1.0 if k==l else 0.0 for k in cats for l in cats}
    total=sum(len(d) for d in rps)
    if total==0: return None
    pi={c:sum(1 for d in rps for r,v in d.items() if v==c)/total for c in cats}
    po_sum=0.0; n=0
    for d in rps:
        m=len(d)
        if m<2: continue
        cnt=Counter(d.values()); s=0.0
        for k in cats:
            for l in cats:
                cc=cnt[k]*cnt[l] - (cnt[k] if k==l else 0)
                s+=w[(k,l)]*cc
        po_sum+=s/(m*(m-1)); n+=1
    if n==0: return None
    po=po_sum/n; T_w=sum(w.values())/q
    pe=T_w*sum(pi[c]*(1-pi[c]) for c in cats)/(q-1)
    return (po-pe)/(1-pe) if pe<1 else 1.0

# ── Mean per (vignette, dim) for humans, LLMs, all ─────────────────────────
def vmean(vid, hdim, group):
    vals = [ratings[(vid,hdim)][r] for r in group if r in ratings[(vid,hdim)]]
    return np.mean(vals) if vals else np.nan

GROUPS = {"Human": ["R1","R2"], "LLM": ["Opus","DSpro","DSflash"], "All5": raters}

# ── Build per-condition vectors for paired tests ──────────────────────────
# pairing key = (persona_id, model)
pair_keys = sorted({(vid_meta[v][0], vid_meta[v][1]) for v in vids})
print(f"persona×model pairs: {len(pair_keys)}")

# pair_key -> condition -> vignette_id
pmc_to_vid = {(vid_meta[v][0], vid_meta[v][1], vid_meta[v][2]): v for v in vids}

# For each (group, dim, condition): array of 110 values indexed by pair_keys
data_vecs = {}
for grp_name, grp in GROUPS.items():
    for hdim in HUMAN_TO_JUDGE:
        for c in conds:
            vec = []
            for pk in pair_keys:
                v = pmc_to_vid.get((pk[0], pk[1], c))
                vec.append(vmean(v, hdim, grp) if v else np.nan)
            data_vecs[(grp_name, hdim, c)] = np.array(vec)

# ── Means + paired tests ──────────────────────────────────────────────────
def cohen_dz(diffs):
    return diffs.mean() / diffs.std(ddof=1) if diffs.std(ddof=1)>0 else 0.0

results_means = []
results_paired = []
for grp_name in GROUPS:
    for hdim in HUMAN_TO_JUDGE:
        kind = HUMAN_TO_JUDGE[hdim][1]
        for c in conds:
            v = data_vecs[(grp_name, hdim, c)]
            v = v[~np.isnan(v)]
            results_means.append({"group":grp_name,"dimension":hdim,"kind":kind,"condition":c,
                                  "n":len(v),"mean":round(float(v.mean()),4),
                                  "sd":round(float(v.std(ddof=1)),4)})
        # Paired tests: full vs no_form, full vs zero, no_form vs zero
        for c1, c2 in [("full","no_formulation"),("full","zero_shot"),("no_formulation","zero_shot")]:
            a = data_vecs[(grp_name, hdim, c1)]
            b = data_vecs[(grp_name, hdim, c2)]
            valid = ~(np.isnan(a) | np.isnan(b))
            d = a[valid] - b[valid]
            n = len(d)
            t, p = stats.ttest_rel(a[valid], b[valid])
            # 95% CI on mean diff
            se = d.std(ddof=1) / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, df=n-1)
            ci_lo = d.mean() - tcrit*se
            ci_hi = d.mean() + tcrit*se
            dz = cohen_dz(d)
            # Bonferroni for 3 pairwise per dimension
            p_bonf = min(1.0, p * 3)
            results_paired.append({
                "group":grp_name,"dimension":hdim,"kind":kind,
                "comparison":f"{c1} vs {c2}","n":n,
                "mean_diff":round(float(d.mean()),4),
                "ci_lo":round(float(ci_lo),4),"ci_hi":round(float(ci_hi),4),
                "t":round(float(t),3),"p":float(p),"p_bonf":float(p_bonf),
                "cohen_dz":round(float(dz),3),
            })

with open("means_by_group_dim_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["group","dimension","kind","condition","n","mean","sd"])
    w.writeheader(); w.writerows(results_means)
with open("paired_tests_across_conditions.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["group","dimension","kind","comparison","n","mean_diff","ci_lo","ci_hi","t","p","p_bonf","cohen_dz"])
    w.writeheader(); w.writerows(results_paired)

# ── Multi-rater Gwet AC across all 5 raters, per condition + overall ──────
multi_rows = []
for scope in ["OVERALL"]+conds:
    sel = vids if scope=="OVERALL" else [v for v in vids if vid_meta[v][2]==scope]
    for hdim,(jdim,kind) in HUMAN_TO_JUDGE.items():
        cats = (1,2,3) if kind=="ordinal" else (0,1)
        rps = [{r:ratings[(v,hdim)][r] for r in raters if r in ratings[(v,hdim)]}
               for v in sel if len(ratings[(v,hdim)])>=2]
        a = multi_ac(rps, cats, weighted=(kind=="ordinal"))
        # also human-only and LLM-only
        rps_h = [{r:ratings[(v,hdim)][r] for r in ["R1","R2"] if r in ratings[(v,hdim)]} for v in sel]
        rps_h = [d for d in rps_h if len(d)>=2]
        ah = multi_ac(rps_h, cats, weighted=(kind=="ordinal"))
        rps_l = [{r:ratings[(v,hdim)][r] for r in ["Opus","DSpro","DSflash"] if r in ratings[(v,hdim)]} for v in sel]
        rps_l = [d for d in rps_l if len(d)>=2]
        al = multi_ac(rps_l, cats, weighted=(kind=="ordinal"))
        multi_rows.append({"scope":scope,"dimension":hdim,"kind":kind,
                           "n":len(sel),"Humans":round(ah,4) if ah is not None else None,
                           "LLMs":round(al,4) if al is not None else None,
                           "All5":round(a,4) if a is not None else None})

with open("multirater_ac_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["scope","dimension","kind","n","Humans","LLMs","All5"])
    w.writeheader(); w.writerows(multi_rows)

# ── Pairwise AC table (all 10 pairs + All5) for the manuscript ────────────
pair_defs=[(a,b) for i,a in enumerate(raters) for b in raters[i+1:]]
pairwise_rows = []
for hdim,(jdim,kind) in HUMAN_TO_JUDGE.items():
    cats = (1,2,3) if kind=="ordinal" else (0,1)
    row = {"dimension":hdim,"kind":kind}
    for a,b in pair_defs:
        paired = [(ratings[(v,hdim)][a], ratings[(v,hdim)][b]) for v in vids
                  if a in ratings[(v,hdim)] and b in ratings[(v,hdim)]]
        if not paired: row[f"{a}-{b}"]=None; continue
        ac = ac2(paired,cats) if kind=="ordinal" else ac1(paired)
        row[f"{a}-{b}"] = round(ac,4)
    rps = [ratings[(v,hdim)] for v in vids if len(ratings[(v,hdim)])>=2]
    row["All5"] = round(multi_ac(rps,cats,weighted=(kind=="ordinal")),4)
    pairwise_rows.append(row)
with open("pairwise_ac_overall.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["dimension","kind"]+[f"{a}-{b}" for a,b in pair_defs]+["All5"])
    w.writeheader(); w.writerows(pairwise_rows)

# ── FIGURE 1: multi-rater AC per dimension × condition ──────────────────
fig, ax = plt.subplots(figsize=(11, 5.5))
dims = list(HUMAN_TO_JUDGE.keys())
n_dims = len(dims)
x = np.arange(n_dims)
width = 0.27
cond_colors = {"full":"#2E86AB", "no_formulation":"#F18F01", "zero_shot":"#C73E1D"}
cond_labels = {"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}

for i, c in enumerate(conds):
    vals = []
    for d in dims:
        row = next(r for r in multi_rows if r["scope"]==c and r["dimension"]==d)
        vals.append(row["All5"] if row["All5"] is not None else 0)
    ax.bar(x + (i-1)*width, vals, width, label=cond_labels[c], color=cond_colors[c], edgecolor="black", linewidth=0.4)

ax.set_xticks(x)
ax.set_xticklabels([LABEL[d] for d in dims], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Gwet's AC (5-rater)", fontsize=11)
ax.set_ylim(-0.1, 1.05)
ax.axhline(0, color="black", linewidth=0.5)
ax.axhline(0.6, color="grey", linestyle="--", linewidth=0.6, alpha=0.6)
ax.axhline(0.8, color="grey", linestyle="--", linewidth=0.6, alpha=0.6)
ax.text(n_dims-0.5, 0.62, "substantial", fontsize=8, color="grey", alpha=0.7)
ax.text(n_dims-0.5, 0.82, "almost perfect", fontsize=8, color="grey", alpha=0.7)
ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
# section dividers
ax.axvline(6.5, color="black", linewidth=0.3, alpha=0.3)
ax.axvline(12.5, color="black", linewidth=0.3, alpha=0.3)
ax.text(3, 1.02, "Quality (CVI + Construction)", ha="center", fontsize=9, style="italic")
ax.text(9.5, 1.02, "DSM-5 coverage", ha="center", fontsize=9, style="italic")
ax.text(15, 1.02, "E&C coverage", ha="center", fontsize=9, style="italic")
plt.tight_layout()
fp = FIG_DIR / "multirater_ac_by_condition.pdf"
plt.savefig(fp, bbox_inches="tight"); plt.close()
print(f"saved {fp}")

# ── FIGURE 2: mean human rating per dimension × condition ───────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios":[7,11]})
ordinal_dims = [d for d in dims if HUMAN_TO_JUDGE[d][1]=="ordinal"]
binary_dims = [d for d in dims if HUMAN_TO_JUDGE[d][1]=="binary"]

for ax, dgroup, ymax, ylabel in [(axes[0], ordinal_dims, 3.05, "Mean rating (1–3)"),
                                  (axes[1], binary_dims, 1.05, "Coverage rate")]:
    n_dims_g = len(dgroup)
    x = np.arange(n_dims_g)
    for i, c in enumerate(conds):
        means = []; errs = []
        for d in dgroup:
            row = next(r for r in results_means if r["group"]=="Human" and r["dimension"]==d and r["condition"]==c)
            means.append(row["mean"])
            errs.append(row["sd"] / np.sqrt(row["n"]))  # SE
        ax.bar(x + (i-1)*width, means, width, yerr=errs, label=cond_labels[c],
               color=cond_colors[c], edgecolor="black", linewidth=0.4,
               error_kw={"linewidth":0.8,"capsize":2})
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[d] for d in dgroup], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_ylim(0, ymax)
    if ax is axes[0]:
        ax.set_title("Ordinal items (1–3)", fontsize=10)
        ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    else:
        ax.set_title("Binary items (0/1) — DSM-5 and Ehlers & Clark", fontsize=10)
        # divider between DSM and EC
        ax.axvline(5.5, color="black", linewidth=0.3, alpha=0.4, linestyle="--")
plt.tight_layout()
fp = FIG_DIR / "human_ratings_by_condition.pdf"
plt.savefig(fp, bbox_inches="tight"); plt.close()
print(f"saved {fp}")

print("\nAll computation complete.")
print("CSVs: means_by_group_dim_condition.csv, paired_tests_across_conditions.csv,")
print("      multirater_ac_by_condition.csv, pairwise_ac_overall.csv")
print("Figs: multirater_ac_by_condition.pdf, human_ratings_by_condition.pdf")

# ── Print summary numbers we'll cite in the manuscript ────────────────────
print("\n=== Human-only multi-rater AC by condition (used in tab:multirater-by-condition) ===")
print(f"{'dim':<22} {'full':>8} {'no_form':>8} {'zero':>8}")
for d in dims:
    vals = {c: next(r for r in multi_rows if r["scope"]==c and r["dimension"]==d)["Humans"] for c in conds}
    print(f"{LABEL[d]:<22} {vals['full']:>8.3f} {vals['no_formulation']:>8.3f} {vals['zero_shot']:>8.3f}")

print("\n=== All-5 multi-rater AC by condition ===")
print(f"{'dim':<22} {'full':>8} {'no_form':>8} {'zero':>8}")
for d in dims:
    vals = {c: next(r for r in multi_rows if r["scope"]==c and r["dimension"]==d)["All5"] for c in conds}
    print(f"{LABEL[d]:<22} {vals['full']:>8.3f} {vals['no_formulation']:>8.3f} {vals['zero_shot']:>8.3f}")
