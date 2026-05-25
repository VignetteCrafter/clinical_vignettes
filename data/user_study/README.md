# User Study Data (Anonymized)

Source: 100 clinicians rated 1,706 vignettes drawn from the 16,500-vignette pool.

## Files
- `ratings_anonymized.csv` — one row per rating. Columns:
  - `participant_id` — anonymized (P001..P100)
  - `item_seq` — order in which the participant saw this item (1..n)
  - `item_id` — internal item code
  - `condition` — full / no_formulation / zero_shot
  - `model` — model that generated the vignette
  - `persona_id` — persona used to seed the vignette (see `../personas/`)
  - `clarity`, `relevance`, `importance` — Likert ratings (1-5)
  - `authorship_ai` — clinician's belief that vignette is AI-authored (0/1)
  - `rt_ms` — response time (ms)
  - `is_attention_check` — True if this row is an attention-check item

- `participants_aggregate.csv` — one row per participant. Demographics are coarsened:
  - `country_region` ∈ {USA, UK/CA/AU, Other}
  - `specialty_coarse` ∈ {Psychology/Psychiatry, General Practice / Primary Care, Nursing, Emergency/Anaesthesia/Trauma, Other Clinical, Other}
  - `years_practice_band` ∈ {0-4, 5-9, 10-19, 20+}

- `attention_checks.csv` — subset of `ratings_anonymized.csv` where `is_attention_check`.

## Anonymization notes
- Raw timestamps removed; replaced with per-participant `item_seq` ordering.
- Free-text fields dropped.
- Country and specialty coarsened to prevent re-identification of rare combinations.
- Raw `.xlsx` is NOT shipped (contained finer-grained demographics).
