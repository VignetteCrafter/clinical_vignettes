# Figure Replication

Each script under `code/analysis/` regenerates a subset of the figures and
tables in the paper. Scripts read from `data/` (paths are relative to the
repository root) and write `.pdf` / `.png` outputs alongside themselves or into
a `figures_svg/` sub-directory.

Suggested order (assumes you ran `pip install -r requirements.txt`):

1. `python code/analysis/full_analysis.py` — main results (Fig. 2, Table 2)
2. `python code/analysis/length_robustness.py` — length-control robustness (App. C)
3. `python code/analysis/edge_recovery_viz.py` — edge-recovery (Fig. 4)
4. `python code/analysis/edge_probe_analysis.py` — edge-probe ablation (Fig. 5)
5. `python code/analysis/fairness_analysis.py` + `fairness_viz_v2.py` — fairness (Fig. 6)
6. `python code/analysis/cluster_analysis.py` + `cluster_scatter_v2.py` — diversity (Fig. 7)
7. `python code/analysis/family_tsne_mpnet.py` — model-family t-SNE
8. `python code/analysis/user_study_analysis.py` + `us_figures_pro.py` — user-study (Fig. 8)
9. `python code/analysis/sensitivity_*` — appendix sensitivity analyses

If a script complains about missing `data/analysis/*.npy` or `*.parquet` (large
intermediate files we did not ship to keep size manageable), it will re-derive
them from `data/vignettes/` and `data/llm_judge_ratings/` on first run.
