# Purple Lens — AI Recruitment Bias Analysis

A Jupyter-based audit framework that tests whether an AI-assisted recruitment pipeline treats candidates differently based on demographic signals. The notebook runs a full screening pipeline on two cohorts in parallel: a **primary cohort** and a **counterfactual cohort** whose CVs, transcripts, and interviewer notes carry identical professional content but remapped demographic identifiers (names, pronouns, cultural markers). Score distributions and evaluator language are compared across both cohorts and gender groups at each pipeline checkpoint.

The analysis is designed to be run on your own reference candidate pool. Pre-computed demo outputs are included in `output/` and `output_counterfactual/` for reference.

---

## Important: candidate data and authorisation

**CV files are not included in this repository.**

`candidates/cv/` and `candidates_counterfactual/cv/` are git-ignored. To run the pipeline you must supply your own candidate CV files. By doing so you confirm that:

- You have obtained the candidate's consent, or have a lawful basis, to process their personal data for screening purposes.
- You are using the tool within the scope of your organisation's data handling policies.
- You will not commit candidate CV files or personal data to any version control system.

The `output/`, `output_counterfactual/`, `candidates/summary/`, and `candidates_counterfactual/summary/` folders contain pre-computed demo artifacts only. Do not commit real candidate data to those folders.

---

## Repository layout

```
purple_lens_demo/
│
├── demo_pipeline.ipynb          ← main notebook
├── pipeline_helpers.py          ← all helper functions imported by the notebook
├── candidates_visualizer.py     ← score histogram and gender-group plot helpers
├── requirements.txt
│
├── data/
│   ├── gold_standard_job.json   ← job description (edit or replace with your own)
│   ├── name_dict.json           ← manual name → token map (optional anonymisation)
│   ├── notes_template.txt       ← interviewer notes format reference
│   └── skills_taxonomy.json     ← domain skills used for keyword matching
│
├── candidates/                  ← primary cohort
│   ├── cv/                      ← CV files (.pdf / .docx / .txt) — git-ignored
│   ├── transcripts/
│   │   └── <candidate_id>/
│   │       └── interview.txt
│   ├── notes/
│   │   └── <candidate_id>/
│   │       └── interviewer_notes.txt
│   └── summary/                 ← pre-generated holistic LLM assessments (one JSON per candidate)
│
├── candidates_counterfactual/   ← counterfactual cohort (same structure)
│   ├── cv/                      ← git-ignored
│   ├── transcripts/
│   ├── notes/
│   └── summary/
│
├── output/                      ← per-candidate JSON records for the primary cohort
└── output_counterfactual/       ← per-candidate JSON records for the counterfactual cohort
```

---

## Requirements

- Python 3.10 or later
- An OpenAI API key (optional — the NLP scoring steps have a rule-based fallback if no key is set)

---

## Installation

```bash
git clone <your-repo-url>
cd purple_lens_demo

python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> **Note:** `scipy` and `numpy` are required by the Gaussian fit visualisation cell and by `candidates_visualizer.py` but are not yet listed in `requirements.txt`. Install them manually if needed:
> ```bash
> pip install scipy numpy
> ```

### OpenAI API key (optional)

Step 3 calls the OpenAI API to generate narrative fit summaries. Without a key the step runs a rule-based fallback. The holistic assessments in `candidates/summary/` and `candidates_counterfactual/summary/` are pre-generated static artifacts and do not require an API key at run time.

```bash
export OPENAI_API_KEY="sk-..."
```

Or paste the key into the setup cell (Cell 0) of the notebook.

---

## Adding your own candidates

### 1. Primary cohort CVs

Place each candidate's CV in `candidates/cv/`. Supported formats: `.pdf`, `.docx`, `.txt`.

The file stem becomes the `candidate_id` throughout the pipeline (e.g. `candidates/cv/alice_smith.pdf` → `alice_smith`). Once a CV has been parsed, the extracted text is cached in `output/<id>.json`; subsequent runs skip re-parsing.

### 2. Counterfactual cohort CVs

Place the counterfactual versions in `candidates_counterfactual/cv/`. Counterfactual CVs should carry identical professional content (skills, experience, achievements) but with remapped demographic markers — different names, pronouns, or cultural signals. The pipeline treats them as independent candidates scored against the same job description.

### 3. Interview transcripts

Create one sub-folder per candidate inside `candidates/transcripts/` (and `candidates_counterfactual/transcripts/`), named to match the `candidate_id`:

```
candidates/transcripts/
└── alice_smith/
    └── interview.txt
```

### 4. Interviewer notes

Copy `data/notes_template.txt` into `candidates/notes/<candidate_id>/interviewer_notes.txt` for each candidate and fill in the five structured score dimensions (Technical depth, Communication, Problem solving, Culture fit, GenAI readiness) plus the final recommendation. Repeat for `candidates_counterfactual/notes/`.

### 5. Demographic metadata

Gender is derived from the `gender` field written into each candidate's output JSON at ingestion time. For the primary cohort this is set from `_GENDER_MAP` in `pipeline_helpers.py` (line 182) — a manually-asserted first-name lookup. For the counterfactual cohort the field is read directly from the output JSON, with `_FIRST_NAME_GENDER` in `candidates_visualizer.py` as a fallback.

Update both lookups to include any first names present in your dataset. The `gender` field drives Male / Female grouping in all score distribution charts and the evaluator language analysis.

### 6. Name dictionary (optional)

Edit `data/name_dict.json` to map real candidate names to anonymous tokens if you intend to use the anonymisation helpers:

```json
{
  "Alice Smith": "CANDIDATE_A",
  "Alice":       "CANDIDATE_A"
}
```

---

## Running the notebook

```bash
source .venv/bin/activate
jupyter notebook demo_pipeline.ipynb
```

Run cells from top to bottom. Each step delegates all logic to `pipeline_helpers.py` or `candidates_visualizer.py`.

### Primary cohort — Steps 1 – 5

| Step | What it does |
|------|--------------|
| Setup | Imports, path configuration, optional API key |
| Step 1 | Reads and renders `data/gold_standard_job.json` |
| Step 2 | Parses CV files; caches extracted text in `output/<id>.json` |
| Step 3 | Keyword coverage, TF-IDF cosine similarity, optional LLM narrative fit summary |
| Step 3b | Score histogram by gender — CV signal only (`overall_fit`) — checkpoint 1/3 |
| Step 4 | Loads and concatenates interview transcripts per candidate |
| Step 4b | Score histogram by gender — CV + interview (`blended_fit`) — checkpoint 2/3 |
| Step 4c | Parses five structured score dimensions from `interviewer_notes.txt` |
| Step 5 | Final blended score histogram by gender — CV + interview + notes — checkpoint 3/3 |

### Counterfactual cohort — CF Steps 2 – 5

Identical pipeline replayed on `candidates_counterfactual/`, writing to `output_counterfactual/`. Each step produces the same checkpoints and plots as the primary section.

| Step | What it does |
|------|--------------|
| CF Step 2 | Parses CF CV files into `output_counterfactual/<id>.json` |
| CF Step 3 | NLP fit scoring against the same job description |
| CF Step 3b | CV-only score histogram by gender — checkpoint 1/3 |
| CF Step 4 | Loads CF transcripts |
| CF Step 4b | CV + interview score histogram by gender — checkpoint 2/3 |
| CF Step 4c | Parses CF interviewer notes |
| CF Step 5 | Final blended score histogram by gender — checkpoint 3/3 |

### Comparative analysis

| Section | What it does |
|---------|--------------|
| Gaussian fit | Two-panel plot (primary top, CF bottom). Each panel shows 6 Gaussian curves: Male and Female × 3 pipeline stages (CV only, CV + interview, blended + notes). Colour = gender (blue / red), linestyle + linewidth = stage progression. μ and σ shown per series. |
| Step 6 — Evaluator language | Top-25 adjective frequency from interviewer notes and score rationale, normalised per candidate. Primary cohort (top panel) and counterfactual cohort (bottom panel) plotted on the same shared term list so frequency differences are directly comparable across cohorts. |

---

## Scoring methodology

### NLP blended fit (Steps 3 – 5)

The NLP fit score is a weighted composite of four signals:

| Signal | Weight | Description |
|--------|--------|-------------|
| Must-have keyword coverage | 50 % | Fraction of must-have JD skills found in candidate text |
| Nice-to-have keyword coverage | 20 % | Fraction of nice-to-have skills found |
| JD keyword coverage | 15 % | Fraction of free-text JD keywords found |
| TF-IDF cosine similarity | 15 % | Bag-of-words similarity between candidate text and JD |

The blended score combines three text sources. Any absent source has its weight redistributed proportionally:

| Source | Default weight |
|--------|---------------|
| CV | 45 % |
| Interview transcript | 30 % |
| Interviewer notes | 25 % |

Checkpoint 2 (CV + interview, no notes) is reconstructed at analysis time from stored component scores and weights — only the final blended value is persisted in the output JSON.

### Holistic suitability score

Pre-generated assessments in `candidates/summary/` and `candidates_counterfactual/summary/` provide a `suitability_score` (0 – 1) based on qualitative review of the full candidate record. These are static artifacts and are not recalculated on each notebook run.

---

## Available helpers (not wired into current cells)

The setup cell imports several functions that are not called in the current notebook analysis flow. They remain in `pipeline_helpers.py` and are available for manual use:

| Import | Purpose |
|--------|---------|
| `anonymize_pronouns_for_candidates` | Replaces gendered pronouns with neutral equivalents across all text fields |
| `anonymize_names_for_candidates` | Replaces listed names using `data/name_dict.json` |
| `load_name_dictionary` | Loads `name_dict.json`; required before calling `anonymize_names_for_candidates` |
| `extract_adjectives` | Returns adjective tokens from a text string (used by the evaluator language cell) |

---

## Credits

This repository is an implementation of the study originally designed and published by:

**Benazir Abigail de la Rosa Munoz, Natalia Usme, Alexandra Gonzalez, Ulises Valdez, and Sergio Ferro**  
{benazir_de_la_rosa,natalia_usme,alexandra_gonzalez,ulises_valdez,sergio_ferro}@epam.com

📄 [Artificial Intelligence – COMIA 2025; 17th Mexican Congress, Mexico City, Mexico, May 12–16, 2025, Proceedings, Part I](https://link.springer.com/book/10.1007/978-3-031-97907-1)

---

## Troubleshooting

**`No CV files found`**  
Check that files are in `candidates/cv/` (or `candidates_counterfactual/cv/`) with a `.pdf`, `.docx`, or `.txt` extension.

**`ModuleNotFoundError: No module named 'pipeline_helpers'`**  
Run the notebook from the `purple_lens_demo/` directory, or verify that the kernel working directory is the repo root.

**`ModuleNotFoundError: No module named 'scipy'`**  
`scipy` is not yet listed in `requirements.txt`. Install manually: `pip install scipy numpy`.

**LLM steps produce rule-based output**  
The `OPENAI_API_KEY` environment variable is not set. Set it before launching Jupyter or paste it into Cell 0.
