# Generating Clinical Vignettes that Preserve Cognitive Formulations

**Anonymous submission for EMNLP 2026.**

This repository accompanies our EMNLP 2026 submission. It contains the
generation pipeline (Forma), the LLM-judge and edge-probe evaluators, the full
set of 16,500 generated vignettes (11 models × 500 personas × 3 conditions),
expert and LLM-judge ratings, anonymized clinician-rating data from our user
study, and the analysis scripts that produce the paper's figures and tables.

## Abstract (paraphrased)

We introduce **Forma**, a pipeline that conditions LLMs on synthetic personas
with explicit cognitive formulations (Ehlers & Clark-style PTSD models) to
generate clinically-grounded patient vignettes. We compare three conditions
(`full` — demographics + self-report + formulation; `no_formulation` —
demographics + self-report only; `zero_shot` — no persona context), evaluate
11 LLMs with an LLM judge calibrated against two expert raters on a 330-item
subsample, and validate with a clinician user study (n=100). Forma vignettes
are rated higher on clarity, relevance, and clinical importance, and recover
the underlying cognitive edges substantially better than ablated conditions.

## Repository layout

```
clinical_vignettes/
├── README.md
├── LICENSE
├── requirements.txt
├── code/
│   ├── forma/          # main library: agents, configs, simulation, scripts
│   └── analysis/       # paper analysis scripts
└── data/
    ├── personas/             # 500 synthetic personas (JSON)
    ├── vignettes/            # 16,500 generated vignettes
    ├── llm_judge_ratings/    # LLM-judge ratings (JSONL)
    ├── edge_probe/           # edge-probe results
    ├── expert_ratings/       # R1/R2 expert ratings on 330-subsample
    └── user_study/           # anonymized clinician ratings
```

## Installation

```bash
pip install -r requirements.txt
```

API keys (only needed if you want to **generate new** vignettes; not needed to
re-run analyses on shipped data) should be placed in a `.env` file in
`code/forma/`:

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
GOOGLE_API_KEY=...
```

A template is at `code/forma/.env.example`.

## Quick start

### Generate a single vignette

```bash
cd code/forma
python scripts/run_model.py deepseek-chat --mode full
```

This drafts personas + vignettes for all 500 personas in `full` mode and
writes them to `data/output/full/deepseek-chat/`. To target a single persona,
pass `--persona-ids 1`.

Modes:
- `full` — demographics + self-report + cognitive formulation
- `no_formulation` — demographics + self-report only
- `zero_shot` — no persona context

### Reproduce a key result

The user-study analysis (Fig. 8 / Table 4 of the paper):

```bash
python code/analysis/user_study_analysis.py
```

This reads `data/user_study/ratings_anonymized.csv` and `data/user_study/
participants_aggregate.csv` and writes mixed-effects tables and a multi-panel
figure.

## Data schema (one-line summaries)

- `data/personas/persona_{i}.json` — `{persona_id, demographics, self_report, active_nodes, agg_edges, formulation}`
- `data/vignettes/{cond}/{model}/experiment_{i}.json` — full generation record incl. vignette text, validator iterations, token counts
- `data/llm_judge_ratings/{cond}/{model}/llm_judge_deepseek-v4-flash.jsonl` — one JSON per vignette with DSM-5 criterion flags, EC components, Likert scores
- `data/edge_probe/edge_probe_deepseek-v4-flash.jsonl` — per-(vignette, edge) presence judgment
- `data/expert_ratings/*.csv` — aggregated expert ratings, inter-rater agreement (R1, R2)
- `data/user_study/ratings_anonymized.csv` — per-rating clinician data (see `data/user_study/README.md`)

## License

All code and data are released under CC-BY-4.0 (see `LICENSE`).

## Note

This is the anonymous review copy of the repository. Author information,
funding acknowledgements, IRB approval numbers, and an extended reproducibility
appendix (including pre-built embedding caches and the t-SNE coordinates used
in the paper) will be added on acceptance.
