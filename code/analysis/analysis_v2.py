import openpyxl, csv, json, pathlib
from collections import defaultdict, Counter
from statistics import mean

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

wb = openpyxl.load_workbook("human_raters_final_v2.xlsx", data_only=True)
ws = wb["Mapped_scores"]
header = [c.value for c in next(ws.iter_rows(max_row=1))]
ratings = defaultdict(dict)
vid_meta = {}
for row in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(header, row))
    vid = d["vignette_id"]; pid = str(d["persona_id"])
    vid_meta[vid] = (pid, d["model"], d["condition"])
    for hdim in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            key = f"{r}_{hdim}"
            if d.get(key) is not None:
                ratings[(vid, hdim)][r] = int(d[key])
vids = sorted(vid_meta)
print(f"vignettes: {len(vids)}")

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
print("Opus:",len(judges["Opus"]),"DSpro:",len(judges["DSpro"]),"DSflash:",len(judges["DSflash"]))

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

def multi(rps, cats, w=None):
    q=len(cats)
    if w is None: w={(k,l):1.0 if k==l else 0.0 for k in cats for l in cats}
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

raters=["R1","R2","Opus","DSpro","DSflash"]
pair_defs=[(a,b) for i,a in enumerate(raters) for b in raters[i+1:]]
conds=["full","no_formulation","zero_shot"]

all_rows=[]
for cond_filter in [None]+conds:
    cond_vids = vids if cond_filter is None else [v for v in vids if vid_meta[v][2]==cond_filter]
    for hdim,(jdim,kind) in HUMAN_TO_JUDGE.items():
        cats=(1,2,3) if kind=="ordinal" else (0,1)
        row={"scope":cond_filter or "OVERALL","dimension":hdim,"kind":kind,"n_vignettes":len(cond_vids)}
        for a,b in pair_defs:
            paired=[(ratings[(v,hdim)][a],ratings[(v,hdim)][b]) for v in cond_vids
                    if a in ratings[(v,hdim)] and b in ratings[(v,hdim)]]
            if not paired:
                row[f"{a}-{b}"]=None; continue
            ac=ac2(paired,cats) if kind=="ordinal" else ac1(paired)
            row[f"{a}-{b}"]=round(ac,4)
        rps=[ratings[(v,hdim)] for v in cond_vids if len(ratings[(v,hdim)])>=2]
        if kind=="ordinal":
            w={(k,l):1-((k-l)/(len(cats)-1))**2 for k in cats for l in cats}
            row["AllFive"]=round(multi(rps,cats,w),4)
        else:
            row["AllFive"]=round(multi(rps,cats),4)
        all_rows.append(row)

hdr=["scope","dimension","kind","n_vignettes"]+[f"{a}-{b}" for a,b in pair_defs]+["AllFive"]
with open("agreement_v2_full.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=hdr); w.writeheader(); w.writerows(all_rows)

ec_gt_rows=[]
for cond_filter in [None,"full","no_formulation","zero_shot"]:
    scope_name = cond_filter or "OVERALL"
    sel_vids = vids if cond_filter is None else [v for v in vids if vid_meta[v][2]==cond_filter]
    for hdim, node in EC_GT_MAP.items():
        for rater in raters:
            pairs=[]
            for v in sel_vids:
                if rater not in ratings[(v,hdim)]: continue
                pid = vid_meta[v][0]
                if pid not in gt_ec: continue
                g = int(node in gt_ec[pid])
                p = int(ratings[(v,hdim)][rater])
                pairs.append((g,p))
            if not pairs: continue
            n=len(pairs); a=ac1(pairs)
            po=sum(1 for x,y in pairs if x==y)/n
            p_gt=sum(x for x,_ in pairs)/n; p_r=sum(y for _,y in pairs)/n
            ec_gt_rows.append({"scope":scope_name,"ec":node,"rater":rater,"n":n,
                               "ac1":round(a,4),"p_o":round(po,4),
                               "p_gt_1":round(p_gt,3),"p_rater_1":round(p_r,3)})

with open("ec_vs_groundtruth_humans_and_judges.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["scope","ec","rater","n","ac1","p_o","p_gt_1","p_rater_1"])
    w.writeheader(); w.writerows(ec_gt_rows)

bucket=defaultdict(list)
for v in vids:
    pid,m,c = vid_meta[v]
    for hdim in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            if r in ratings[(v,hdim)]:
                bucket[(m,c,hdim)].append(ratings[(v,hdim)][r])
DIMS=list(HUMAN_TO_JUDGE.keys())
models=sorted({vid_meta[v][1] for v in vids})
rows_means=[]
for m in models:
    for c in conds:
        row={"model":m,"condition":c}
        for d in DIMS:
            v_=bucket[(m,c,d)]
            row[d]=round(mean(v_),4) if v_ else None
        rows_means.append(row)
with open("human_means_by_model_condition_v2.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["model","condition"]+DIMS); w.writeheader(); w.writerows(rows_means)

print("Files written.")
print()
print("="*135)
print("OVERALL agreement (n=330) - AC1 binary / AC2-quadratic ordinal")
print("="*135)
print(f"{'dim':<22} {'kind':<7} {'R1-R2':>6} | {'R1-O':>6} {'R1-Pr':>6} {'R1-Fl':>6} | {'R2-O':>6} {'R2-Pr':>6} {'R2-Fl':>6} | {'O-Pr':>6} {'O-Fl':>6} {'Pr-Fl':>6} | {'All5':>6}")
print("-"*135)
for r in all_rows:
    if r["scope"]!="OVERALL": continue
    print(f"{r['dimension']:<22} {r['kind']:<7} {r['R1-R2']:>6.3f} | "
          f"{r['R1-Opus']:>6.3f} {r['R1-DSpro']:>6.3f} {r['R1-DSflash']:>6.3f} | "
          f"{r['R2-Opus']:>6.3f} {r['R2-DSpro']:>6.3f} {r['R2-DSflash']:>6.3f} | "
          f"{r['Opus-DSpro']:>6.3f} {r['Opus-DSflash']:>6.3f} {r['DSpro-DSflash']:>6.3f} | {r['AllFive']:>6.3f}")

print()
print("="*120)
print("EC vs GROUND TRUTH (active_nodes) - AC1 per rater")
print("="*120)
EC_ORDER=["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
for scope in ["OVERALL","full","no_formulation","zero_shot"]:
    print(f"\n--- {scope.upper()} ---")
    print(f"{'EC':<24} " + " ".join(f"{r:>9}" for r in raters))
    for ec in EC_ORDER:
        vals=[]
        for r in raters:
            m = next((x for x in ec_gt_rows if x["scope"]==scope and x["ec"]==ec and x["rater"]==r), None)
            vals.append(f"{m['ac1']:>9.3f}" if m else "      ---")
        print(f"{ec:<24} " + " ".join(vals))
