# PTSD Vignette Rating App

A Streamlit web application for expert clinicians to rate AI-generated PTSD vignettes on clinical validity, construction quality, DSM-5 criteria, and the Ehlers & Clark model.

---

## Setup

### 1. Install Dependencies

```bash
cd code/forma/rating_app
pip install -r requirements.txt
```

### 2. Configure Supabase Credentials

Open [`.streamlit/secrets.toml`](.streamlit/secrets.toml) and fill in your Supabase project URL and API key:

```toml
[supabase]
url = "https://your-project-id.supabase.co"
key = "your-anon-or-service-role-key"
```

- **URL**: Supabase dashboard → Settings → API → Project URL
- **Key**: Supabase dashboard → Settings → API → `anon` / `public` key (or `service_role` key for unrestricted access)

### 3. Create Tables in Supabase

In the Supabase SQL editor, create the two required tables:

**`ratings` table** — stores vignette ratings:

```sql
create table ratings (
  id uuid primary key default gen_random_uuid(),
  timestamp text,
  rater_id text,
  vignette_number integer,
  vignette_id text,
  persona_id text,
  model text,
  condition text,
  clarity integer,
  relevance integer,
  representativeness integer,
  g1_grounded integer,
  g2_narrative integer,
  g3_explicit integer,
  g4_relevant integer,
  dsm_a integer,
  dsm_b integer,
  dsm_c integer,
  dsm_d integer,
  dsm_e integer,
  dsm_g integer,
  ec_threat integer,
  ec_appraisals integer,
  ec_memory integer,
  ec_strategies integer,
  ec_triggers integer
);
```

**`rater_demographics` table** — stores clinician background info (collected once per rater):

```sql
create table rater_demographics (
  id uuid primary key default gen_random_uuid(),
  rater_id text,
  timestamp text,
  title text,
  sex text,
  years_practice integer,
  work_status text,
  specialty text,
  degree text,
  licensure text,
  english text,
  country text
);
```

> **Note:** If you have Row Level Security (RLS) enabled, make sure to add an insert policy that allows the API key you are using to write to both tables. The simplest option during development is to disable RLS on both tables.

### 4. Ensure Vignette Data Exists

The app looks for vignette data at `data/rating_pool.json` (relative to the `forma/` directory). If that file is not found it falls back to `data/demo_pool.json`. Each JSON file should be an array of vignette objects:

```json
[
  {
    "vignette_id": "v_001",
    "persona_id": "p_001",
    "model": "claude-sonnet-4-6",
    "condition": "full",
    "vignette": "<p>Vignette text here...</p>"
  }
]
```

---

## Running the App

```bash
streamlit run Home.py
```

The app will be available at `http://localhost:8501`.

---

## How It Works

1. **Login** — Clinician enters their full name. The app deterministically assigns them one of three vignette pools (110 vignettes each).
2. **Demographics** — A one-time questionnaire collects professional background and is saved to `rater_demographics`.
3. **Rating** — Each vignette goes through five steps:
   - **Read** — Review the full vignette text
   - **Content Validity** — Rate Clarity, Relevance, and Importance (1–3)
   - **Construction Quality** — Rate four Evans guidelines (1–3)
   - **DSM-5 Validity** — Yes/No checklist for six DSM-5 criteria
   - **Ehlers & Clark Model** — Yes/No checklist for five E&C components
4. **Auto-save** — Responses are saved to Supabase after each completed vignette. Raters can close the browser and resume later.

---

## Project Structure

```
rating_app/
├── .streamlit/
│   ├── config.toml          # UI theme
│   └── secrets.toml         # Supabase credentials (fill this in)
├── Home.py                  # Landing page
├── requirements.txt
├── pages/
│   └── 1_Rate_Vignettes.py  # Core rating interface
└── utils/
    ├── __init__.py
    ├── sheets.py            # Supabase REST API wrapper
    └── vignettes.py         # Loads vignette JSON data
```
