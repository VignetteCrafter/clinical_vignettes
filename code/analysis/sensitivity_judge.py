"""Sensitivity analysis #3 (cheap part): EC-component recovery by judge identity.

Compares Opus, DSpro, Flash against the prompted active_nodes gold on the
330-vignette evaluation subsample, per condition. If the +MCC pattern in
the full condition replicates across all three LLM judges, the recovery
result is not Flash-specific.
"""
import pandas as pd, json, numpy as np
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, f1_score

PERSONAS = json.load(open(r"data/analysis/persona_cognitive_cache.json"))
# active_nodes uses names like "Triggers","Threat","Memory","Negative Appraisals","Maladaptive Strategies"
# CSV columns use "ec_threat","ec_appraisals","ec_memory","ec_strategies","ec_triggers"
COMPONENT_MAP = {
    "ec_triggers":   "Triggers",
    "ec_appraisals": "Negative Appraisals",
    "ec_memory":     "Memory",
    "ec_threat":     "Threat",
    "ec_strategies": "Maladaptive Strategies",
}

def gold(persona_id, component_name):
    """Return 1 if component_name is in persona's active_nodes."""
    p = PERSONAS.get(str(persona_id))
    if p is None: return None
    return int(component_name in p["active_nodes"])

# Load three judges on the 330 subsample
opus = pd.read_csv(r"data/llm_judge/opus_deepseek_pro/llm_judge_claude-opus-4-5.csv")
dspro = pd.read_csv(r"data/llm_judge/opus_deepseek_pro/llm_judge_deepseek-v4-pro.csv")

# Flash JSONLs scattered across {condition}/{model}/llm_judge_deepseek-v4-flash.jsonl
# But Opus/DSpro have vignette_id V001..V330 with persona_id mapping.
# Need to find Flash for the same 330 vignettes.
# Flash uses vignette_id like "full_gpt-5.4_2", with persona_id "2".
# Opus/DSpro reference persona_id 252,299,etc. — these are the full 500-persona IDs.
# Different ID space. We need to match on (condition, model, persona_id).

import glob, os
flash_rows = []
for jp in glob.glob(r"data/llm_judge/*/*/llm_judge_deepseek-v4-flash.jsonl"):
    cond = jp.split(os.sep)[-3]
    mdl  = jp.split(os.sep)[-2]
    with open(jp) as f:
        for line in f:
            r = json.loads(line)
            flash_rows.append(r)
flash = pd.DataFrame(flash_rows)
flash["persona_id"] = flash["persona_id"].astype(str)
print(f"Flash total rows: {len(flash)}")

# Match Opus 330 to Flash on (condition, model, persona_id)
opus["persona_id"] = opus["persona_id"].astype(str)
dspro["persona_id"] = dspro["persona_id"].astype(str)
key_cols = ["model","condition","persona_id"]
flash_subset = flash.merge(opus[key_cols], on=key_cols, how="inner")
print(f"Flash subset matching Opus 330: {len(flash_subset)}")

def per_judge_metrics(df, name):
    out = []
    for cond in ["full","no_formulation","zero_shot"]:
        sub = df[df["condition"] == cond]
        for col, comp_name in COMPONENT_MAP.items():
            g, p = [], []
            for _, r in sub.iterrows():
                gv = gold(r["persona_id"], comp_name)
                if gv is None: continue
                g.append(gv)
                p.append(int(r[col]))
            g, p = np.array(g), np.array(p)
            if len(g) == 0 or g.sum() == 0 or g.sum() == len(g) or p.sum() == 0 or p.sum() == len(p):
                out.append((name, cond, comp_name.replace("Negative ","Neg.").replace("Maladaptive ","Mal."),
                            len(g), g.mean(), p.mean(), float("nan"), float("nan"), float("nan")))
                continue
            out.append((name, cond, comp_name.replace("Negative ","Neg.").replace("Maladaptive ","Mal."),
                        len(g), g.mean(), p.mean(),
                        matthews_corrcoef(g, p),
                        balanced_accuracy_score(g, p),
                        f1_score(g, p, zero_division=0)))
    return out

rows = []
rows += per_judge_metrics(opus, "Opus")
rows += per_judge_metrics(dspro, "DSpro")
rows += per_judge_metrics(flash_subset, "Flash")

out = pd.DataFrame(rows, columns=["judge","condition","component","n","prev_gold","prev_pred","MCC","BAcc","F1"])
out.to_csv("sensitivity_judge_component.csv", index=False)

# Pretty print: condition x component x judge MCC
piv = out.pivot_table(index=["condition","component"], columns="judge", values="MCC")
print("\nMCC by judge x condition x component:")
print(piv.to_string(float_format=lambda x: f"{x:+.3f}"))
print("\nsaved sensitivity_judge_component.csv")
