"""Sensitivity analysis #2: edge-weight threshold robustness.

We currently treat edge weight > 0 as positive in the edge-recovery analysis.
Re-compute classification metrics at multiple thresholds to show the MCC = +0.41
result is not a threshold artefact.
"""
import pandas as pd, numpy as np
from sklearn.metrics import matthews_corrcoef, f1_score, precision_score, recall_score, balanced_accuracy_score

df = pd.read_csv("edge_probe_records.csv")
print("Total records:", len(df))
print("Conditions:", df["condition"].unique())
print("Weight range:", df["weight"].min(), df["weight"].max())
print("Existing gold col uses threshold 0; verifying:", ((df["weight"] > 0) == df["gold"].astype(bool)).mean())
print()

def gwet_ac1(y_true, y_pred):
    """Gwet's AC1 for two raters on binary labels."""
    n = len(y_true)
    if n == 0: return float("nan")
    po = (y_true == y_pred).mean()
    p1 = (y_true.sum() + y_pred.sum()) / (2 * n)
    pe = 2 * p1 * (1 - p1)
    if pe >= 1: return float("nan")
    return (po - pe) / (1 - pe)

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.5]
rows = []
for cond in ["full", "no_formulation", "zero_shot"]:
    sub = df[df["condition"] == cond].copy()
    for thr in THRESHOLDS:
        gold = (sub["weight"] > thr).astype(int).values
        pred = sub["pred"].astype(int).values
        if gold.sum() == 0 or gold.sum() == len(gold):
            rows.append((cond, thr, len(gold), gold.mean(), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")))
            continue
        rows.append((
            cond, thr, len(gold), gold.mean(),
            precision_score(gold, pred, zero_division=0),
            recall_score(gold, pred, zero_division=0),
            f1_score(gold, pred, zero_division=0),
            matthews_corrcoef(gold, pred),
            gwet_ac1(gold, pred),
        ))

out = pd.DataFrame(rows, columns=["condition","threshold","n","prevalence","P","R","F1","MCC","AC1"])
print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)))
out.to_csv("sensitivity_edge_threshold.csv", index=False)
print("\nsaved sensitivity_edge_threshold.csv")
