# Data

## Layout

- `personas/` — 500 synthetic personas (one JSON per persona).
  Each persona has: demographics (age, gender, ethnicity, relationship_status,
  occupation, trauma_type, PCL-5), self-report items (Triggers, Threat, etc.),
  and a cognitive formulation (active_nodes + agg_edges with weights).

- `vignettes/{condition}/{model}/experiment_{persona_id}.json` —
  16,500 generated vignettes:
    - 3 conditions: `full`, `no_formulation`, `zero_shot`
    - 11 models (full/no_formulation) — 14 models in `vignettes/full/`
    - 500 personas × condition × model
  Each JSON contains: persona context used, model config, generated vignette,
  validator iterations, token counts.

- `llm_judge_ratings/{condition}/{model}/llm_judge_deepseek-v4-flash.jsonl` —
  LLM-judge ratings (DSM-5 criterion coverage + EC component + Likert).
  One JSONL per (condition, model).

- `edge_probe/edge_probe_deepseek-v4-flash.jsonl` —
  Edge-probe results: presence/absence of each cognitive edge in each vignette.

- `expert_ratings/` — Aggregated R1+R2 expert ratings on a 330-vignette subsample,
  plus inter-rater agreement summaries.

- `user_study/` — Anonymized clinician ratings (see `user_study/README.md`).

## Synthetic vs. human data

All vignettes and personas are LLM-generated synthetic text. They contain no PII.
Only the `user_study/` data derives from human participants; it has been
anonymized as described in `user_study/README.md`.
