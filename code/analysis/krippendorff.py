import openpyxl, csv, json, pathlib
from collections import defaultdict
from itertools import combinations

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

# Load humans
wb = openpyxl.load_workbook("human_raters_final_v2.xlsx", data_only=True)
ws = wb["Mapped_scores"]
header = [c.value for c in next(ws.iter_rows(max_row=1))]
ratings = defaultdict(dict)
vid_meta = {}
for row in ws.iter_rows(min_row=2, values_only=True):
    d = dict(zip(header, row))
    vid = d["vignette_id"]; vid_meta[vid] = (str(d["persona_id"]), d["model"], d["condition"])
    for hdim in HUMAN_TO_JUDGE:
        for r in ("R1","R2"):
            key = f"{r}_{hdim}"
            if d.get(key) is not None:
                ratings[(vid, hdim)][r] = int(d[key])

# Load judges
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

def krippendorff(unit_ratings, kind):
    """unit_ratings: list of dicts {rater: cat}. kind: 'nominal' or 'interval'."""
    pairable = [d for d in unit_ratings if len(d) >= 2]
    if not pairable: return None
    cats = sorted({v for d in pairable for v in d.values()})
    if len(cats) < 2: return 1.0  # constant ratings: perfect agreement

    if kind == "nominal":
        delta = lambda c, k: 0 if c == k else 1
    else:  # interval
        delta = lambda c, k: (c - k) ** 2

    # Coincidence matrix C[c][k] = count of ordered pairs in same unit, weighted by 1/(m_u - 1)
    C = defaultdict(float)
    for d in pairable:
        m = len(d)
        vals = list(d.values())
        for i in range(m):
            for j in range(m):
                if i != j:
                    C[(vals[i], vals[j])] += 1.0 / (m - 1)

    n_total = sum(C.values())
    n_c = {c: sum(C[(c, k)] for k in cats) for c in cats}

    D_o = sum(C[(c, k)] * delta(c, k) for c in cats for k in cats) / n_total
    D_e = sum(n_c[c] * n_c[k] * delta(c, k) for c in cats for k in cats) / (n_total * (n_total - 1))

    if D_e == 0: return 1.0 if D_o == 0 else None
    return 1 - D_o / D_e

raters = ["R1","R2","Opus","DSpro","DSflash"]
conds = ["full","no_formulation","zero_shot"]
vids = sorted(vid_meta)

# Compute Krippendorff per dimension, per scope, for several rater subsets
SUBSETS = {
    "Humans (R1+R2)": ["R1","R2"],
    "LLMs (Opus+DSpro+DSflash)": ["Opus","DSpro","DSflash"],
    "All 5": ["R1","R2","Opus","DSpro","DSflash"],
}

rows = []
for scope in ["OVERALL"] + conds:
    sel_vids = vids if scope == "OVERALL" else [v for v in vids if vid_meta[v][2] == scope]
    for hdim, (jdim, kind) in HUMAN_TO_JUDGE.items():
        k_kind = "interval" if kind == "ordinal" else "nominal"
        row = {"scope": scope, "dimension": hdim, "kind": kind}
        for subset_name, subset in SUBSETS.items():
            ur = []
            for v in sel_vids:
                d = {r: ratings[(v, hdim)][r] for r in subset if r in ratings[(v, hdim)]}
                if len(d) >= 2: ur.append(d)
            alpha = krippendorff(ur, k_kind)
            row[subset_name] = round(alpha, 4) if alpha is not None else None
        rows.append(row)

with open("krippendorff_by_condition.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["scope","dimension","kind"]+list(SUBSETS))
    w.writeheader(); w.writerows(rows)

for scope in ["OVERALL"] + conds:
    print(f"\n=== {scope.upper()} ===")
    print(f"{'dimension':<22} {'kind':<7} {'Humans':>10} {'LLMs':>10} {'All5':>10}")
    for r in rows:
        if r["scope"] != scope: continue
        h = f"{r['Humans (R1+R2)']:>10.3f}" if r["Humans (R1+R2)"] is not None else "    --   "
        l = f"{r['LLMs (Opus+DSpro+DSflash)']:>10.3f}" if r["LLMs (Opus+DSpro+DSflash)"] is not None else "    --   "
        a = f"{r['All 5']:>10.3f}" if r["All 5"] is not None else "    --   "
        print(f"{r['dimension']:<22} {r['kind']:<7} {h} {l} {a}")
print("\nwrote krippendorff_by_condition.csv")
