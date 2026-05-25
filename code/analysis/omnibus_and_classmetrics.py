"""Compute:
  (1) Omnibus tests across 3 conditions per dimension:
       - RM-ANOVA F for ordinal items (treated as approximately interval, standard for 1-3 scales)
       - Cochran's Q for binary items
       - Plus a non-parametric backup (Friedman) for ordinal
  (2) For GT recovery (full condition only):
       - Per EC component, per rater: precision, recall, F1, balanced accuracy, MCC, alongside the AC1 we already have.
"""
import openpyxl, csv, json, pathlib, math
from collections import defaultdict
import numpy as np
from scipy import stats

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

# ── Load humans ─────────────────────────────────────────────────────────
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

# ── Load LLM judges ─────────────────────────────────────────────────────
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

# Ground truth (active_nodes)
gt_ec_full = {}
for p in pathlib.Path("vignette_crafter/data/output/full/gpt-5.4").glob("experiment_*.json"):
    d = json.load(open(p, encoding="utf-8"))
    gt_ec_full[str(d["persona_id"])] = set(d.get("active_nodes") or [])

# ── (1) Omnibus tests on humans (R1+R2 averaged) ─────────────────────────
vids = sorted(vid_meta)
pair_keys = sorted({(vid_meta[v][0], vid_meta[v][1]) for v in vids})
pmc_to_vid = {(vid_meta[v][0], vid_meta[v][1], vid_meta[v][2]): v for v in vids}
conds = ["full","no_formulation","zero_shot"]

def vmean(vid, hdim, group):
    vals = [ratings[(vid,hdim)][r] for r in group if r in ratings[(vid,hdim)]]
    return np.mean(vals) if vals else np.nan

GROUPS = {"Human": ["R1","R2"], "LLM": ["Opus","DSpro","DSflash"]}

def rm_anova_3cond(mat):
    """mat: array shape (n_subjects, 3). Returns F, p.
    Uses standard formula for one-way RM-ANOVA.
    """
    n, k = mat.shape
    grand = mat.mean()
    cond_means = mat.mean(axis=0)
    subj_means = mat.mean(axis=1)
    SS_within = ((mat - subj_means[:,None]) ** 2).sum()
    SS_cond = n * ((cond_means - grand) ** 2).sum()
    # SS_error = SS_within - SS_cond  -- the subject×condition residual
    SS_error = SS_within - SS_cond
    df_cond = k - 1
    df_error = (n - 1) * (k - 1)
    MS_cond = SS_cond / df_cond
    MS_error = SS_error / df_error if df_error > 0 else np.nan
    F = MS_cond / MS_error if MS_error > 0 else np.nan
    p = stats.f.sf(F, df_cond, df_error) if not np.isnan(F) else np.nan
    return F, p, df_cond, df_error

def cochrans_q(mat):
    """mat: array shape (n_subjects, k=3) of 0/1. Returns Q, p, df."""
    n, k = mat.shape
    row_sum = mat.sum(axis=1)
    col_sum = mat.sum(axis=0)
    N = mat.sum()
    num = (k - 1) * (k * (col_sum ** 2).sum() - N ** 2)
    denom = k * N - (row_sum ** 2).sum()
    Q = num / denom if denom > 0 else 0.0
    df = k - 1
    p = stats.chi2.sf(Q, df) if denom > 0 else 1.0
    return Q, p, df

def friedman(mat):
    """Friedman chi2 for ordinal data."""
    n, k = mat.shape
    # ranks within each subject
    ranks = np.array([stats.rankdata(row) for row in mat])
    R = ranks.sum(axis=0)
    chi2_F = 12 / (n * k * (k + 1)) * (R ** 2).sum() - 3 * n * (k + 1)
    df = k - 1
    p = stats.chi2.sf(chi2_F, df)
    return chi2_F, p, df

omnibus_rows = []
for grp_name, grp in GROUPS.items():
    for hdim, (jdim, kind) in HUMAN_TO_JUDGE.items():
        mat = []
        for pk in pair_keys:
            row_vals = []
            ok = True
            for c in conds:
                v = pmc_to_vid.get((pk[0], pk[1], c))
                m = vmean(v, hdim, grp) if v else np.nan
                if np.isnan(m): ok = False; break
                row_vals.append(m)
            if ok: mat.append(row_vals)
        mat = np.array(mat)
        if len(mat) == 0:
            omnibus_rows.append({"group":grp_name,"dimension":hdim,"kind":kind,"n":0,
                                 "rm_anova_F":None,"rm_anova_p":None,
                                 "cochrans_Q":None,"cochrans_p":None,
                                 "friedman_chi2":None,"friedman_p":None})
            continue
        # ANOVA on all
        F, p_anova, dfc, dfe = rm_anova_3cond(mat)
        # Friedman on all
        chi2_F, p_friedman, df_friedman = friedman(mat)
        # Cochran's Q only on binary 0/1 — humans-avg yields {0, 0.5, 1}. Round to nearest int? Better: use any-rater logic.
        # For binary: redefine mat using OR (any rater says yes) or AND or majority. Standard is to operate on individual ratings.
        # We'll only report Cochran's Q for raw individual ratings, summed over raters.
        cq = None; cp = None
        if kind == "binary":
            # Combine: per (persona, model, condition) sum the binary ratings across raters in the group
            # Use the simpler approach: per pk, treat each rater-condition combination separately
            # Cochran's Q needs 0/1; we'll dichotomize the rater-mean at >= 0.5
            mat_bin = (mat >= 0.5).astype(int)
            Q, p_q, df_q = cochrans_q(mat_bin)
            cq, cp = Q, p_q
        omnibus_rows.append({"group":grp_name,"dimension":hdim,"kind":kind,"n":int(len(mat)),
                             "rm_anova_F":round(float(F),3),"rm_anova_p":float(p_anova),
                             "cochrans_Q":round(float(cq),3) if cq is not None else None,
                             "cochrans_p":float(cp) if cp is not None else None,
                             "friedman_chi2":round(float(chi2_F),3),"friedman_p":float(p_friedman)})

with open("omnibus_tests_3cond.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["group","dimension","kind","n","rm_anova_F","rm_anova_p","cochrans_Q","cochrans_p","friedman_chi2","friedman_p"])
    w.writeheader(); w.writerows(omnibus_rows)

print("=== Omnibus tests (humans, 3 conditions, n=110 (persona×model) units) ===")
print(f"{'dim':<22} {'kind':<7} {'F':>7} {'p_ANOVA':>10} {'chi2_F':>8} {'p_Fried':>10} {'Q':>8} {'p_Coch':>10}")
for r in omnibus_rows:
    if r["group"]!="Human": continue
    f_str = f"{r['rm_anova_F']:>7.2f}" if r["rm_anova_F"] is not None else "      -"
    p_a = f"{r['rm_anova_p']:.2e}" if r["rm_anova_p"] is not None else "    -"
    ch_f = f"{r['friedman_chi2']:>8.2f}" if r["friedman_chi2"] is not None else "       -"
    p_f = f"{r['friedman_p']:.2e}" if r["friedman_p"] is not None else "    -"
    q = f"{r['cochrans_Q']:>8.2f}" if r["cochrans_Q"] is not None else "       -"
    p_c = f"{r['cochrans_p']:.2e}" if r["cochrans_p"] is not None else "    -"
    print(f"{r['dimension']:<22} {r['kind']:<7} {f_str} {p_a:>10} {ch_f} {p_f:>10} {q} {p_c:>10}")

# ── (2) Classification metrics for GT recovery ───────────────────────────
def classify_metrics(gold, pred):
    g = np.array(gold); p = np.array(pred)
    tp = int(((g==1) & (p==1)).sum())
    tn = int(((g==0) & (p==0)).sum())
    fp = int(((g==0) & (p==1)).sum())
    fn = int(((g==1) & (p==0)).sum())
    acc = (tp+tn) / len(g) if len(g) else 0
    prec = tp / (tp+fp) if (tp+fp) else float("nan")
    rec  = tp / (tp+fn) if (tp+fn) else float("nan")
    spec = tn / (tn+fp) if (tn+fp) else float("nan")
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) and not np.isnan(prec) and not np.isnan(rec) and (prec+rec)>0 else float("nan")
    bal_acc = (rec + spec) / 2 if not np.isnan(rec) and not np.isnan(spec) else float("nan")
    # MCC
    denom = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc = (tp*tn - fp*fn) / denom if denom > 0 else 0.0
    # AC1 for comparison
    n = len(g)
    po = (tp+tn)/n
    p1 = (tp+fp)/n; p2 = (tp+fn)/n
    pi = (p1+p2)/2; pe = 2*pi*(1-pi)
    ac1 = (po-pe)/(1-pe) if pe<1 else 1.0
    return {"n":n,"tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "accuracy":round(acc,4),"precision":round(prec,4),"recall":round(rec,4),
            "specificity":round(spec,4),"f1":round(f1,4),"balanced_acc":round(bal_acc,4),
            "mcc":round(mcc,4),"ac1":round(ac1,4)}

# ── Scope A: All 500 personas × 10 crafters (gpt-4o-mini excluded), full only ──
EXCL_4O = {"gpt-4o-mini"}
EC_NAMES = ["Triggers","Negative Appraisals","Memory","Threat","Maladaptive Strategies"]
EC_JUDGE_FIELD = {"Triggers":"ec_triggers","Negative Appraisals":"ec_appraisals",
                  "Memory":"ec_memory","Threat":"ec_threat","Maladaptive Strategies":"ec_strategies"}

# Load all 5,000 DSflash full-condition predictions
flash_full = []
for crafter_dir in (pathlib.Path("vignette_crafter/data/llm_judge/full")).iterdir():
    if crafter_dir.name in EXCL_4O: continue
    jf = crafter_dir/"llm_judge_deepseek-v4-flash.jsonl"
    if not jf.exists(): continue
    for line in open(jf, encoding="utf-8"):
        r = json.loads(line); flash_full.append(r)
print(f"\nDSflash full-condition records (gpt-4o-mini excluded): {len(flash_full)}")

scope_a_rows = []
for ec in EC_NAMES:
    jf = EC_JUDGE_FIELD[ec]
    gold = []; pred = []
    for r in flash_full:
        pid = str(r["persona_id"])
        if pid not in gt_ec_full: continue
        gold.append(int(ec in gt_ec_full[pid]))
        pred.append(int(r[jf]))
    metrics = classify_metrics(gold, pred)
    metrics.update({"scope":"500p × 10m (full, gpt-4o-mini excl)","rater":"DSflash","ec":ec})
    scope_a_rows.append(metrics)

# ── Scope B: 330 subsample, full only (n=110), all 5 raters ─────────────
sel_full = [v for v in vids if vid_meta[v][2] == "full"]
scope_b_rows = []
RATERS = ["R1","R2","Opus","DSpro","DSflash"]
for rater in RATERS:
    for ec in EC_NAMES:
        hdim = next(h for h,n in EC_GT_MAP.items() if n==ec)
        gold=[]; pred=[]
        for v in sel_full:
            if rater not in ratings[(v,hdim)]: continue
            pid = vid_meta[v][0]
            if pid not in gt_ec_full: continue
            gold.append(int(ec in gt_ec_full[pid]))
            pred.append(int(ratings[(v,hdim)][rater]))
        m = classify_metrics(gold, pred)
        m.update({"scope":"330 subsample (full, n=110)","rater":rater,"ec":ec})
        scope_b_rows.append(m)

all_metric_rows = scope_a_rows + scope_b_rows
fieldnames = ["scope","rater","ec","n","tp","tn","fp","fn","accuracy","precision","recall","specificity","f1","balanced_acc","mcc","ac1"]
with open("gt_recovery_classification_metrics.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader(); w.writerows(all_metric_rows)

print("\n=== Scope A: DSflash on full condition, 500p × 10 models ===")
print(f"{'EC':<24} {'n':>5} {'P':>6} {'R':>6} {'F1':>6} {'BAcc':>6} {'MCC':>6} {'AC1':>6}")
for r in scope_a_rows:
    print(f"{r['ec']:<24} {r['n']:>5} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} {r['balanced_acc']:>6.3f} {r['mcc']:>6.3f} {r['ac1']:>6.3f}")

print("\n=== Scope B: 330 subsample, full condition, per rater ===")
for rater in RATERS:
    print(f"\n[{rater}]")
    print(f"{'EC':<24} {'P':>6} {'R':>6} {'F1':>6} {'BAcc':>6} {'MCC':>6} {'AC1':>6}")
    for r in scope_b_rows:
        if r["rater"] != rater: continue
        print(f"{r['ec']:<24} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1']:>6.3f} {r['balanced_acc']:>6.3f} {r['mcc']:>6.3f} {r['ac1']:>6.3f}")

print("\nFiles written: omnibus_tests_3cond.csv, gt_recovery_classification_metrics.csv")
