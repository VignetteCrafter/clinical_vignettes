"""Build per-condition versions of:
  - Per-rater means
  - Pairwise cluster AC (R1-R2, H-LLM, LLM-LLM, All-5)
  - GT recovery (P/R/F1/MCC/AC1) for DSflash on full vs no_form vs zero
  - GT recovery 5-rater × 5-EC on 330 subsample for all 3 conditions
"""
import openpyxl, csv, json, pathlib, math
from collections import defaultdict
import numpy as np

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
EC_GT_MAP = {
    "ec_triggers":"Triggers","ec_neg_appraisals":"Negative Appraisals",
    "ec_trauma_memory":"Memory","ec_current_threat":"Threat","ec_maladaptive":"Maladaptive Strategies",
}

wb = openpyxl.load_workbook("human_raters_final_v2.xlsx", data_only=True); ws = wb["Mapped_scores"]
hdr = [c.value for c in next(ws.iter_rows(max_row=1))]
ratings = defaultdict(dict); vid_meta={}
for row in ws.iter_rows(min_row=2, values_only=True):
    d=dict(zip(hdr,row)); vid=d["vignette_id"]
    vid_meta[vid]=(str(d["persona_id"]),d["model"],d["condition"])
    for hd in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            k=f"{r}_{hd}"
            if d.get(k) is not None: ratings[(vid,hd)][r]=int(d[k])

jr = pathlib.Path("vignette_crafter/data/llm_judge")
judges={"Opus":{},"DSpro":{},"DSflash":{}}
for jn, fn in [("Opus","llm_judge_claude-opus-4-5.csv"),("DSpro","llm_judge_deepseek-v4-pro.csv")]:
    for r in csv.DictReader(open(jr/"opus_deepseek_pro"/fn, encoding="utf-8")):
        judges[jn][r["vignette_id"]]=r
flash={}
for cd in jr.iterdir():
    if not cd.is_dir() or cd.name=="opus_deepseek_pro": continue
    for cr in cd.iterdir():
        jf=cr/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf,encoding="utf-8"):
            r=json.loads(line); flash[(str(r["persona_id"]),r["model"],r["condition"])]=r
for r in csv.DictReader(open("vignette_crafter/data/eval_vignettes_330.csv",encoding="utf-8-sig")):
    k=(r["persona_id"],r["model"],r["condition"])
    if k in flash: judges["DSflash"][r["vignette_id"]]=flash[k]
for jn in ("Opus","DSpro","DSflash"):
    for vid,jrow in judges[jn].items():
        for hd,(jd,_) in HUMAN_TO_JUDGE.items():
            v=jrow.get(jd)
            if v in (None,""): continue
            ratings[(vid,hd)][jn]=int(v)

# Active_nodes GT
gt_ec = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    gt_ec[str(d["persona_id"])] = set(d.get("active_nodes") or [])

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

def pair_ac(vids_sel, a, b, hdim, kind):
    cats = (1,2,3) if kind=="ordinal" else (0,1)
    paired=[(ratings[(v,hdim)][a], ratings[(v,hdim)][b]) for v in vids_sel
            if a in ratings[(v,hdim)] and b in ratings[(v,hdim)]]
    if not paired: return None
    return ac2(paired,cats) if kind=="ordinal" else ac1(paired)

raters=["R1","R2","Opus","DSpro","DSflash"]
conds=["full","no_formulation","zero_shot"]
vids=sorted(vid_meta)

# ── Mean rating per rater per condition per dim ───────────────────────────
print("Computing per-rater means by condition...")
mean_rows = []
for d in HUMAN_TO_JUDGE:
    for c in conds:
        vs = [v for v in vids if vid_meta[v][2]==c]
        row = {"dimension":d,"condition":c,"n":len(vs)}
        for r in raters:
            vals = [ratings[(v,d)][r] for v in vs if r in ratings[(v,d)]]
            row[r] = round(float(np.mean(vals)),3) if vals else None
        mean_rows.append(row)
with open("means_by_rater_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["dimension","condition","n"]+raters)
    w.writeheader(); w.writerows(mean_rows)

# ── Per-condition cluster pairwise AC ─────────────────────────────────────
H_LLM_PAIRS = [("R1","Opus"),("R1","DSpro"),("R1","DSflash"),
               ("R2","Opus"),("R2","DSpro"),("R2","DSflash")]
LLM_PAIRS = [("Opus","DSpro"),("Opus","DSflash"),("DSpro","DSflash")]

cluster_rows = []
for d, (jdim, kind) in HUMAN_TO_JUDGE.items():
    for c in conds:
        vs = [v for v in vids if vid_meta[v][2]==c]
        rr = pair_ac(vs, "R1", "R2", d, kind)
        hl_vals = [pair_ac(vs,a,b,d,kind) for a,b in H_LLM_PAIRS]
        hl = float(np.mean([x for x in hl_vals if x is not None]))
        ll_vals = [pair_ac(vs,a,b,d,kind) for a,b in LLM_PAIRS]
        ll = float(np.mean([x for x in ll_vals if x is not None]))
        cluster_rows.append({"dimension":d,"kind":kind,"condition":c,"n":len(vs),
                             "R1_R2":round(rr,3),"H_LLM":round(hl,3),"LLM_LLM":round(ll,3)})
with open("cluster_pairwise_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["dimension","kind","condition","n","R1_R2","H_LLM","LLM_LLM"])
    w.writeheader(); w.writerows(cluster_rows)

# ── GT recovery for DSflash on full/no_form/zero (all 500p × 10m, gpt-4o-mini excluded) ──
def classify(gold, pred):
    g=np.array(gold); p=np.array(pred)
    if len(g)==0: return None
    tp=int(((g==1)&(p==1)).sum()); tn=int(((g==0)&(p==0)).sum())
    fp=int(((g==0)&(p==1)).sum()); fn=int(((g==1)&(p==0)).sum())
    n=len(g)
    prec=tp/(tp+fp) if (tp+fp) else float("nan")
    rec=tp/(tp+fn) if (tp+fn) else float("nan")
    spec=tn/(tn+fp) if (tn+fp) else float("nan")
    f1=2*prec*rec/(prec+rec) if (prec+rec)>0 and not np.isnan(prec) and not np.isnan(rec) else float("nan")
    bal=(rec+spec)/2 if not np.isnan(rec) and not np.isnan(spec) else float("nan")
    denom=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=(tp*tn-fp*fn)/denom if denom>0 else 0.0
    po=(tp+tn)/n
    p1=(tp+fp)/n; p2=(tp+fn)/n
    pi=(p1+p2)/2; pe=2*pi*(1-pi)
    a1=(po-pe)/(1-pe) if pe<1 else 1.0
    return {"n":n,"precision":round(prec,3),"recall":round(rec,3),"f1":round(f1,3),
            "balanced_acc":round(bal,3),"mcc":round(mcc,3),"ac1":round(a1,3)}

EC_NAMES = ["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
EC_JFIELD = {"Triggers":"ec_triggers","Negative Appraisals":"ec_appraisals",
             "Memory":"ec_memory","Threat":"ec_threat","Maladaptive Strategies":"ec_strategies"}
EXCL_4O = {"gpt-4o-mini"}

# Build DSflash records grouped by condition (excluding gpt-4o-mini, full set ~5000 per condition)
ds_by_cond = {c:[] for c in conds}
for c in conds:
    cond_dir = pathlib.Path(f"vignette_crafter/data/llm_judge/{c}")
    for crafter_dir in cond_dir.iterdir():
        if crafter_dir.name in EXCL_4O: continue
        jf = crafter_dir/"llm_judge_deepseek-v4-flash.jsonl"
        if not jf.exists(): continue
        for line in open(jf, encoding="utf-8"):
            ds_by_cond[c].append(json.loads(line))

dsf_rows = []
for c in conds:
    for ec in EC_NAMES:
        jf = EC_JFIELD[ec]
        gold=[]; pred=[]
        for r in ds_by_cond[c]:
            pid=str(r["persona_id"])
            if pid not in gt_ec: continue
            gold.append(int(ec in gt_ec[pid]))
            pred.append(int(r[jf]))
        m = classify(gold, pred)
        if m:
            m.update({"condition":c,"ec":ec})
            dsf_rows.append(m)
with open("gt_recovery_dsflash_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["condition","ec","n","precision","recall","f1","balanced_acc","mcc","ac1"])
    w.writeheader(); w.writerows(dsf_rows)

# ── GT recovery 5-rater on 330 subsample, per condition ─────────────────
gt330_rows = []
for c in conds:
    sel = [v for v in vids if vid_meta[v][2]==c]
    for rater in raters:
        for ec in EC_NAMES:
            hdim = next(h for h,n in EC_GT_MAP.items() if n==ec)
            gold=[]; pred=[]
            for v in sel:
                if rater not in ratings[(v,hdim)]: continue
                pid = vid_meta[v][0]
                if pid not in gt_ec: continue
                gold.append(int(ec in gt_ec[pid]))
                pred.append(int(ratings[(v,hdim)][rater]))
            m = classify(gold, pred)
            if m:
                m.update({"condition":c,"rater":rater,"ec":ec})
                gt330_rows.append(m)
with open("gt_recovery_330_by_condition.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["condition","rater","ec","n","precision","recall","f1","balanced_acc","mcc","ac1"])
    w.writeheader(); w.writerows(gt330_rows)

print("Done. Files: means_by_rater_condition.csv, cluster_pairwise_by_condition.csv,")
print("            gt_recovery_dsflash_by_condition.csv, gt_recovery_330_by_condition.csv")

# Quick check
print("\n=== DSflash GT recovery by condition (all 5000 each) ===")
for c in conds:
    print(f"--- {c.upper()} ---")
    print(f"{'EC':<24} {'P':>5} {'R':>5} {'F1':>5} {'BAcc':>5} {'MCC':>5} {'AC1':>5}")
    for ec in EC_NAMES:
        r = next((x for x in dsf_rows if x["condition"]==c and x["ec"]==ec), None)
        if r: print(f"{ec:<24} {r['precision']:>5.2f} {r['recall']:>5.2f} {r['f1']:>5.2f} {r['balanced_acc']:>5.2f} {r['mcc']:>5.2f} {r['ac1']:>5.2f}")

print("\n=== Means per rater per condition (sample of dims) ===")
print(f"{'dim':<22} {'cond':<16} {'R1':>5} {'R2':>5} {'Opus':>5} {'DSpro':>5} {'Flash':>5}")
for d in ["Clarity","Importance","ec_current_threat","ec_maladaptive"]:
    for c in conds:
        r = next(x for x in mean_rows if x["dimension"]==d and x["condition"]==c)
        print(f"{d:<22} {c:<16} {r['R1']:>5.2f} {r['R2']:>5.2f} {r['Opus']:>5.2f} {r['DSpro']:>5.2f} {r['DSflash']:>5.2f}")
