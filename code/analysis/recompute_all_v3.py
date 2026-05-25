"""Re-run every analysis used in the manuscript on the v3 dataset.
Produces all CSVs and figures, mirrors what was used to fill the LaTeX tables.
"""
import openpyxl, csv, json, pathlib, math
from collections import defaultdict, Counter
from statistics import mean
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

OVERLEAF = pathlib.Path.home() / "overleaf/69e62bf22f22e9e11fd6ceb0"
FIG_DIR = OVERLEAF / "latex" / "figures" / "results"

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
EC_GT_MAP = {"ec_triggers":"Triggers","ec_neg_appraisals":"Negative Appraisals",
             "ec_trauma_memory":"Memory","ec_current_threat":"Threat","ec_maladaptive":"Maladaptive Strategies"}
LABEL = {"Clarity":"Clarity","Relevance":"Relevance","Importance":"Importance",
         "g1_grounded":"Grounded","g2_narrative":"Narrative","g3_explicit":"Explicit",
         "g4_relevant_only":"Focused","dsm_A_trauma":"DSM-A","dsm_B_intrusion":"DSM-B",
         "dsm_C_avoidance":"DSM-C","dsm_D_negcog":"DSM-D","dsm_E_hyperarousal":"DSM-E",
         "dsm_G_impairment":"DSM-G","ec_current_threat":"Threat","ec_neg_appraisals":"Appraisals",
         "ec_trauma_memory":"Memory","ec_maladaptive":"Strategies","ec_triggers":"Triggers"}

# ── Load v3 ────────────────────────────────────────────────────────────────
wb = openpyxl.load_workbook("human_raters_final_v3.xlsx", data_only=True); ws = wb["Dataset"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
ratings = defaultdict(dict); vid_meta = {}
for row in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(hdr, row)); vid = d["vignette_id"]
    vid_meta[vid] = (str(d["persona_id"]), d["model"], d["condition"])
    for hd in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            k = f"{r}_{hd}"
            if d.get(k) is not None:
                ratings[(vid, hd)][r] = int(d[k])

# ── Load LLM judges ────────────────────────────────────────────────────────
jr = pathlib.Path("vignette_crafter/data/llm_judge")
judges = {"Opus":{}, "DSpro":{}, "DSflash":{}}
for jn, fn in [("Opus","llm_judge_claude-opus-4-5.csv"),("DSpro","llm_judge_deepseek-v4-pro.csv")]:
    for r in csv.DictReader(open(jr/"opus_deepseek_pro"/fn, encoding="utf-8")):
        judges[jn][r["vignette_id"]] = r
flash = {}
for cd in jr.iterdir():
    if not cd.is_dir() or cd.name == "opus_deepseek_pro": continue
    for cr in cd.iterdir():
        jf = cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            r = json.loads(line); flash[(str(r["persona_id"]),r["model"],r["condition"])] = r
for r in csv.DictReader(open("vignette_crafter/data/eval_vignettes_330.csv", encoding="utf-8-sig")):
    k = (r["persona_id"], r["model"], r["condition"])
    if k in flash: judges["DSflash"][r["vignette_id"]] = flash[k]
for jn in ("Opus","DSpro","DSflash"):
    for vid, jrow in judges[jn].items():
        for hd,(jd,_) in HUMAN_TO_JUDGE.items():
            v = jrow.get(jd)
            if v in (None,""): continue
            ratings[(vid,hd)][jn] = int(v)

gt_ec = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    gt_ec[str(d["persona_id"])] = set(d.get("active_nodes") or [])

raters = ["R1","R2","Opus","DSpro","DSflash"]
conds = ["full","no_formulation","zero_shot"]
vids = sorted(vid_meta)
print(f"vignettes: {len(vids)}")

# ── Stats ──────────────────────────────────────────────────────────────────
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
    if weighted: w={(k,l):1-((k-l)/(q-1))**2 for k in cats for l in cats}
    else: w={(k,l):1.0 if k==l else 0.0 for k in cats for l in cats}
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
                cc=cnt[k]*cnt[l]-(cnt[k] if k==l else 0)
                s+=w[(k,l)]*cc
        po_sum+=s/(m*(m-1)); n+=1
    if n==0: return None
    po=po_sum/n; T_w=sum(w.values())/q
    pe=T_w*sum(pi[c]*(1-pi[c]) for c in cats)/(q-1)
    return (po-pe)/(1-pe) if pe<1 else 1.0
def cls_metrics(gold, pred):
    g=np.array(gold); p=np.array(pred)
    if len(g)==0: return None
    tp=int(((g==1)&(p==1)).sum()); tn=int(((g==0)&(p==0)).sum())
    fp=int(((g==0)&(p==1)).sum()); fn=int(((g==1)&(p==0)).sum())
    n=len(g)
    prec=tp/(tp+fp) if (tp+fp) else float("nan")
    rec=tp/(tp+fn) if (tp+fn) else float("nan")
    spec=tn/(tn+fp) if (tn+fp) else float("nan")
    f1=2*prec*rec/(prec+rec) if (prec+rec)>0 and not math.isnan(prec) else float("nan")
    bal=(rec+spec)/2 if not math.isnan(rec) and not math.isnan(spec) else float("nan")
    den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=(tp*tn-fp*fn)/den if den>0 else 0.0
    po=(tp+tn)/n; p1=(tp+fn)/n; p2=(tp+fp)/n; pi=(p1+p2)/2; pe=2*pi*(1-pi)
    a1=(po-pe)/(1-pe) if pe<1 else 1.0
    return {"n":n,"P":round(prec,3),"R":round(rec,3),"F1":round(f1,3),
            "BAcc":round(bal,3),"MCC":round(mcc,3),"AC1":round(a1,3)}

# ── 1) Mean ratings per rater per condition ─────────────────────────────────
mean_rows=[]
for d in HUMAN_TO_JUDGE:
    for c in conds:
        vs = [v for v in vids if vid_meta[v][2]==c]
        row={"dimension":d,"condition":c,"n":len(vs)}
        for r in raters:
            vals=[ratings[(v,d)][r] for v in vs if r in ratings[(v,d)]]
            row[r]=round(float(np.mean(vals)),3) if vals else None
        mean_rows.append(row)
with open("means_by_rater_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["dimension","condition","n"]+raters); w.writeheader(); w.writerows(mean_rows)

# ── 2) Cluster pairwise (R1-R2, H-LLM, LLM-LLM, All-5) per condition ─────
H_LLM_PAIRS = [("R1","Opus"),("R1","DSpro"),("R1","DSflash"),
               ("R2","Opus"),("R2","DSpro"),("R2","DSflash")]
LLM_PAIRS = [("Opus","DSpro"),("Opus","DSflash"),("DSpro","DSflash")]
def pair_ac(vs, a, b, hdim, kind):
    cats=(1,2,3) if kind=="ordinal" else (0,1)
    paired=[(ratings[(v,hdim)][a],ratings[(v,hdim)][b]) for v in vs
            if a in ratings[(v,hdim)] and b in ratings[(v,hdim)]]
    if not paired: return None
    return ac2(paired,cats) if kind=="ordinal" else ac1(paired)

cluster_rows=[]
for d,(jdim,kind) in HUMAN_TO_JUDGE.items():
    for c in conds:
        vs=[v for v in vids if vid_meta[v][2]==c]
        rr=pair_ac(vs,"R1","R2",d,kind)
        hl=float(np.mean([x for x in [pair_ac(vs,a,b,d,kind) for a,b in H_LLM_PAIRS] if x is not None]))
        ll=float(np.mean([x for x in [pair_ac(vs,a,b,d,kind) for a,b in LLM_PAIRS] if x is not None]))
        cats=(1,2,3) if kind=="ordinal" else (0,1)
        rps=[{r:ratings[(v,d)][r] for r in raters if r in ratings[(v,d)]} for v in vs if len(ratings[(v,d)])>=2]
        a5=multi_ac(rps,cats,weighted=(kind=="ordinal"))
        cluster_rows.append({"dimension":d,"kind":kind,"condition":c,"n":len(vs),
                             "R1_R2":round(rr,3),"H_LLM":round(hl,3),"LLM_LLM":round(ll,3),
                             "All5":round(a5,3) if a5 is not None else None})
with open("cluster_pairwise_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["dimension","kind","condition","n","R1_R2","H_LLM","LLM_LLM","All5"]); w.writeheader(); w.writerows(cluster_rows)

# ── 3) Mean ratings + paired tests + omnibus ──────────────────────────────
pair_keys = sorted({(vid_meta[v][0], vid_meta[v][1]) for v in vids})
pmc_to_vid = {(vid_meta[v][0], vid_meta[v][1], vid_meta[v][2]): v for v in vids}

def vmean(vid, hdim, group):
    vals=[ratings[(vid,hdim)][r] for r in group if r in ratings[(vid,hdim)]]
    return np.mean(vals) if vals else np.nan
GROUPS={"Human":["R1","R2"], "LLM":["Opus","DSpro","DSflash"]}

means_paired=[]; paired_tests=[]; omnibus=[]
for grp,grp_r in GROUPS.items():
    for d,(jdim,kind) in HUMAN_TO_JUDGE.items():
        for c in conds:
            v_=data=data=None
            vec=[]
            for pk in pair_keys:
                v=pmc_to_vid.get((pk[0],pk[1],c))
                vec.append(vmean(v,d,grp_r) if v else np.nan)
            vec=np.array(vec); valid=vec[~np.isnan(vec)]
            means_paired.append({"group":grp,"dimension":d,"kind":kind,"condition":c,
                                 "n":len(valid),"mean":round(float(valid.mean()),4),
                                 "sd":round(float(valid.std(ddof=1)),4) if len(valid)>1 else None})
        # Build matrix for omnibus
        mat=[]
        for pk in pair_keys:
            row_vals=[]; ok=True
            for c in conds:
                v=pmc_to_vid.get((pk[0],pk[1],c))
                m=vmean(v,d,grp_r) if v else np.nan
                if np.isnan(m): ok=False; break
                row_vals.append(m)
            if ok: mat.append(row_vals)
        mat=np.array(mat)
        if len(mat)>0:
            n,k=mat.shape
            grand=mat.mean(); cond_means=mat.mean(axis=0); subj_means=mat.mean(axis=1)
            SS_within=((mat-subj_means[:,None])**2).sum()
            SS_cond=n*((cond_means-grand)**2).sum()
            SS_error=SS_within-SS_cond
            dfc=k-1; dfe=(n-1)*(k-1)
            F=(SS_cond/dfc)/(SS_error/dfe) if SS_error>0 else np.nan
            p_anova=stats.f.sf(F,dfc,dfe) if not np.isnan(F) else np.nan
            # Cochran for binary
            cq=None; cp=None
            if kind=="binary":
                mat_bin=(mat>=0.5).astype(int)
                rs=mat_bin.sum(axis=1); cs=mat_bin.sum(axis=0); N=mat_bin.sum()
                num=(k-1)*(k*(cs**2).sum()-N**2); den=k*N-(rs**2).sum()
                cq=num/den if den>0 else 0.0
                cp=stats.chi2.sf(cq,k-1) if den>0 else 1.0
            omnibus.append({"group":grp,"dimension":d,"kind":kind,
                            "rm_anova_F":round(float(F),3),"rm_anova_p":float(p_anova),
                            "cochrans_Q":round(float(cq),3) if cq is not None else None,
                            "cochrans_p":float(cp) if cp is not None else None})
        # Pairwise t-tests
        for c1,c2 in [("full","no_formulation"),("full","zero_shot"),("no_formulation","zero_shot")]:
            a=[];b=[]
            for pk in pair_keys:
                va=pmc_to_vid.get((pk[0],pk[1],c1)); vb=pmc_to_vid.get((pk[0],pk[1],c2))
                if va and vb:
                    ma=vmean(va,d,grp_r); mb=vmean(vb,d,grp_r)
                    if not (np.isnan(ma) or np.isnan(mb)): a.append(ma); b.append(mb)
            if len(a)<2: continue
            a=np.array(a); b=np.array(b); diff=a-b
            t,p=stats.ttest_rel(a,b)
            se=diff.std(ddof=1)/np.sqrt(len(diff))
            tcrit=stats.t.ppf(0.975,df=len(diff)-1)
            dz=diff.mean()/diff.std(ddof=1) if diff.std(ddof=1)>0 else 0.0
            paired_tests.append({"group":grp,"dimension":d,"kind":kind,
                                 "comparison":f"{c1} vs {c2}","n":len(diff),
                                 "mean_diff":round(float(diff.mean()),4),
                                 "ci_lo":round(float(diff.mean()-tcrit*se),4),
                                 "ci_hi":round(float(diff.mean()+tcrit*se),4),
                                 "t":round(float(t),3),"p":float(p),
                                 "p_bonf":float(min(1.0,p*3)),
                                 "cohen_dz":round(float(dz),3)})

with open("means_by_group_dim_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["group","dimension","kind","condition","n","mean","sd"]); w.writeheader(); w.writerows(means_paired)
with open("paired_tests_across_conditions.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["group","dimension","kind","comparison","n","mean_diff","ci_lo","ci_hi","t","p","p_bonf","cohen_dz"]); w.writeheader(); w.writerows(paired_tests)
with open("omnibus_tests_3cond.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["group","dimension","kind","rm_anova_F","rm_anova_p","cochrans_Q","cochrans_p"]); w.writeheader(); w.writerows(omnibus)

# ── 4) GT recovery: per-rater per-condition for 330 set ──────────────────
gt330=[]
for c in conds:
    sel=[v for v in vids if vid_meta[v][2]==c]
    for rater in raters:
        for ec in EC_GT_MAP.values():
            hdim=next(h for h,nm in EC_GT_MAP.items() if nm==ec)
            gold=[]; pred=[]
            for v in sel:
                if rater not in ratings[(v,hdim)]: continue
                pid=vid_meta[v][0]
                if pid not in gt_ec: continue
                gold.append(int(ec in gt_ec[pid])); pred.append(int(ratings[(v,hdim)][rater]))
            m=cls_metrics(gold,pred)
            if m:
                m.update({"condition":c,"rater":rater,"ec":ec})
                gt330.append(m)
with open("gt_recovery_330_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["condition","rater","ec","n","P","R","F1","BAcc","MCC","AC1"]); w.writeheader(); w.writerows(gt330)

# ── 5) GT recovery: pooled R1+R2 per condition (n=200, excl gpt-4o-mini) ──
pooled_rows=[]
for c in conds:
    sel=[v for v in vids if vid_meta[v][2]==c and vid_meta[v][1]!="gpt-4o-mini"]
    for ec_name, hdim in [(v,k) for k,v in EC_GT_MAP.items()]:
        hdim_field = next(h for h,nm in EC_GT_MAP.items() if nm==ec_name)
        gold=[]; pred=[]
        for v in sel:
            pid=vid_meta[v][0]
            if pid not in gt_ec: continue
            g=int(ec_name in gt_ec[pid])
            for r in ("R1","R2"):
                if r in ratings[(v,hdim_field)]:
                    gold.append(g); pred.append(int(ratings[(v,hdim_field)][r]))
        m=cls_metrics(gold,pred)
        if m:
            m.update({"condition":c,"ec":ec_name})
            pooled_rows.append(m)
with open("gt_recovery_pooled_humans_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["condition","ec","n","P","R","F1","BAcc","MCC","AC1"]); w.writeheader(); w.writerows(pooled_rows)

# ── 6) DSflash GT recovery on 5000 (excl 4o-mini) per condition ──────────
EC_NAMES=["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
EC_JFIELD={"Triggers":"ec_triggers","Negative Appraisals":"ec_appraisals",
           "Memory":"ec_memory","Threat":"ec_threat","Maladaptive Strategies":"ec_strategies"}
ds_by_cond={c:[] for c in conds}
for c in conds:
    cd=pathlib.Path(f"vignette_crafter/data/llm_judge/{c}")
    for crd in cd.iterdir():
        if crd.name=="gpt-4o-mini": continue
        jf=crd/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf,encoding="utf-8"):
            ds_by_cond[c].append(json.loads(line))
dsf_rows=[]
for c in conds:
    for ec in EC_NAMES:
        jf=EC_JFIELD[ec]
        gold=[]; pred=[]
        for r in ds_by_cond[c]:
            pid=str(r["persona_id"])
            if pid not in gt_ec: continue
            gold.append(int(ec in gt_ec[pid])); pred.append(int(r[jf]))
        m=cls_metrics(gold,pred)
        if m: m.update({"condition":c,"ec":ec}); dsf_rows.append(m)
with open("gt_recovery_dsflash_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["condition","ec","n","P","R","F1","BAcc","MCC","AC1"]); w.writeheader(); w.writerows(dsf_rows)

# ── FIGURES ───────────────────────────────────────────────────────────────
FIG_DIR.mkdir(parents=True, exist_ok=True)
dims=list(HUMAN_TO_JUDGE.keys())
cond_colors={"full":"#2E86AB","no_formulation":"#F18F01","zero_shot":"#C73E1D"}
cond_lbl={"full":"Full","no_formulation":"No-formulation","zero_shot":"Zero-shot"}

# multirater AC by condition
fig,ax=plt.subplots(figsize=(11,5.5))
x=np.arange(len(dims)); width=0.27
for i,c in enumerate(conds):
    vals=[]
    for d in dims:
        row=next((r for r in cluster_rows if r["condition"]==c and r["dimension"]==d),None)
        vals.append(row["All5"] if row and row["All5"] is not None else 0)
    ax.bar(x+(i-1)*width, vals, width, label=cond_lbl[c], color=cond_colors[c], edgecolor="black", linewidth=0.4)
ax.set_xticks(x); ax.set_xticklabels([LABEL[d] for d in dims], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Gwet's AC (5-rater)", fontsize=11); ax.set_ylim(-0.1, 1.05)
ax.axhline(0, color="black", linewidth=0.5)
ax.axhline(0.6, color="grey", linestyle="--", linewidth=0.6, alpha=0.6)
ax.axhline(0.8, color="grey", linestyle="--", linewidth=0.6, alpha=0.6)
ax.text(len(dims)-0.5, 0.62, "substantial", fontsize=8, color="grey", alpha=0.7)
ax.text(len(dims)-0.5, 0.82, "almost perfect", fontsize=8, color="grey", alpha=0.7)
ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
ax.axvline(6.5, color="black", linewidth=0.3, alpha=0.3)
ax.axvline(12.5, color="black", linewidth=0.3, alpha=0.3)
ax.text(3, 1.02, "Quality (CVI + Construction)", ha="center", fontsize=9, style="italic")
ax.text(9.5, 1.02, "DSM-5 coverage", ha="center", fontsize=9, style="italic")
ax.text(15, 1.02, "E&C coverage", ha="center", fontsize=9, style="italic")
plt.tight_layout()
plt.savefig(FIG_DIR/"multirater_ac_by_condition.pdf", bbox_inches="tight"); plt.close()

# Human ratings by condition
fig,axes=plt.subplots(1,2,figsize=(13,5.0), gridspec_kw={"width_ratios":[7,11]})
ordinal_dims=[d for d in dims if HUMAN_TO_JUDGE[d][1]=="ordinal"]
binary_dims=[d for d in dims if HUMAN_TO_JUDGE[d][1]=="binary"]
for ax,dgroup,ymax,ylabel in [(axes[0],ordinal_dims,3.05,"Mean rating (1–3)"),(axes[1],binary_dims,1.05,"Coverage rate")]:
    n_dg=len(dgroup); x=np.arange(n_dg)
    for i,c in enumerate(conds):
        means=[];errs=[]
        for d in dgroup:
            row=next(r for r in means_paired if r["group"]=="Human" and r["dimension"]==d and r["condition"]==c)
            means.append(row["mean"]); errs.append(row["sd"]/np.sqrt(row["n"]) if row["sd"] else 0)
        ax.bar(x+(i-1)*width, means, width, yerr=errs, label=cond_lbl[c],
               color=cond_colors[c], edgecolor="black", linewidth=0.4, error_kw={"linewidth":0.8,"capsize":2})
    ax.set_xticks(x); ax.set_xticklabels([LABEL[d] for d in dgroup], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10); ax.set_ylim(0, ymax)
    if ax is axes[0]:
        ax.set_title("Ordinal items (1–3)", fontsize=10)
        ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    else:
        ax.set_title("Binary items (0/1) — DSM-5 and Ehlers & Clark", fontsize=10)
        ax.axvline(5.5, color="black", linewidth=0.3, alpha=0.4, linestyle="--")
plt.tight_layout()
plt.savefig(FIG_DIR/"human_ratings_by_condition.pdf", bbox_inches="tight"); plt.close()
print("Figures saved to", FIG_DIR)
print("\nDONE.")
