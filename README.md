# CV Screening Pipeline — Demo

A Jupyter-based research workflow for screening candidates against a job description. The pipeline processes CVs and interview transcripts through sequential steps: ingestion, NLP scoring, holistic LLM assessment, pronoun and name anonymisation, and visualisation — with demographic group comparison.

---

## Important: candidate data and authorization

**CV files are not included in this repository.**

`candidates/cv/` is git-ignored. To run the pipeline you must supply your own candidate CV files. By doing so you confirm that:

- You have obtained the candidate's consent, or have a lawful basis, to process their personal data for screening purposes.
- You are using the tool within the scope of your organisation's data handling policies.
- You will not commit candidate CV files or personal data to any version control system.

The `output/` and `candidates/summary/` folders in this repo contain a pre-computed demo analysis only. Do not commit real candidate data to those folders either.

---

## Repository layout

```
purple_lens_demo/
│
├── demo_pipeline.ipynb        ← main notebook (11 steps, one cell each)
├── pipeline_helpers.py        ← all helper functions imported by the notebook
├── candidates_visualizer.py   ← histogram / distribution plot helpers
├── requirements.txt
│
├── data/
│   ├── gold_standard_job.json ← job description (edit or replace with your own)
│   ├── name_dict.json         ← manual name → token map for anonymisation (step 9)
│   └── notes_template.txt     ← interviewer notes format reference
│
├── candidates/
│   ├── cv/                    ← add CV files here (.pdf / .docx / .txt) — git-ignored
│   ├── transcripts/
│   │   └── <candidate_id>/    ← one sub-folder per candidate, named to match CV stem
│   │       └── interview.txt
│   ├── notes/
│   │   └── <candidate_id>/
│   │       └── interviewer_notes.txt
│   ├── summary/               ← pre-generated holistic LLM assessments (one JSON per candidate)
│   └── name_mapping.json      ← record of any first-name anonymisation applied
│
└── output/                    ← per-candidate JSON records (written by the notebook)
```

---

## Requirements

- Python 3.10 or later
- An OpenAI API key (optional — every step has a rule-based fallback if no key is set)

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

### (Optional) OpenAI API key

Steps 3 calls the OpenAI API to generate narrative fit summaries. Without a key the step uses a rule-based fallback. The holistic LLM assessments in `candidates/summary/` are pre-generated static artifacts and do not require an API key at run time.

```bash
export OPENAI_API_KEY="sk-..."
```

Or paste the key into the setup cell (Cell 0) of the notebook.

---

## Adding your own candidates

### 1. CV files

Place each candidate's CV in `candidates/cv/`. Supported formats: `.pdf`, `.docx`, `.txt`.

The file stem becomes the candidate ID throughout the pipeline. For example, `candidates/cv/alice_smith.pdf` is tracked as `alice_smith`. Once a CV has been parsed, the extracted text is cached in `output/alice_smith.json`; subsequent runs skip re-parsing the PDF.

### 2. Interview transcripts

Create one sub-folder per candidate inside `candidates/transcripts/`, named to match the candidate ID. Place plain-text transcript files inside:

```
candidates/transcripts/
└── alice_smith/
    └── interview.txt
```

### 3. Interviewer notes

Create one sub-folder per candidate inside `candidates/notes/`. Copy `data/notes_template.txt` into each folder as `interviewer_notes.txt` and fill in the structured scores:

```
candidates/notes/
└── alice_smith/
    └── interviewer_notes.txt
```

### 4. Demographic metadata

Gender is derived at ingestion from the candidate's first name via a manually-asserted lookup table in `pipeline_helpers.py` (`_GENDER_MAP`). This is a researcher-assigned label, not an inference — consistent with résumé correspondence audit methodology. Update `_GENDER_MAP` to include any first names present in your dataset:

```python
_GENDER_MAP = {"alice": "female", "bob": "male", ...}
```

The `gender` field drives the Male / Female grouping in all score distribution histograms.

### 5. Name dictionary (step 9)

Edit `data/name_dict.json` to map real candidate names to anonymous tokens. Include both full and short forms, and remove the `_comment` placeholder key before running:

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

Run cells from top to bottom. Each cell is labelled and delegates all logic to `pipeline_helpers.py`.

| Cell | Step | What it does |
|------|------|--------------|
| 0 | Setup | Imports, path configuration, optional API key |
| 1 | Load JD | Reads `data/gold_standard_job.json` and displays it |
| 2 | Ingest CVs | Parses CV files; caches extracted text in `output/<id>.json` |
| 3 | NLP fit + summary | Keyword coverage, TF-IDF cosine similarity, optional LLM fit narrative |
| 3b | Score checkpoint 1 | Blended fit histogram — CV signal only |
| 4 | Transcripts | Loads and combines interview transcripts per candidate |
| 4b | Score checkpoint 2 | Blended fit histogram — CV + interview |
| 4c | Interviewer notes | Parses structured scores from `candidates/notes/` |
| 5 | Final scoring | Blends all three sources; prints ranked leaderboard |
| 8 | Pronoun anonymisation | Replaces gendered pronouns with neutral equivalents |
| 9 | Name anonymisation | Replaces listed names using `data/name_dict.json` |
| 10 | Adjective histogram | Top-N adjective frequency across all candidate texts |
| 11 | Suitability scores | Plots LLM holistic suitability scores by gender group |

Intermediate results are saved to `output/<candidate_id>.json` after each step.

---

## Scoring methodology

### NLP blended fit (steps 3–5)

The NLP fit score is a weighted composite:

| Signal | Weight | Description |
|--------|--------|-------------|
| Must-have keyword coverage | 50 % | Fraction of must-have JD skills found in text |
| Nice-to-have keyword coverage | 20 % | Fraction of nice-to-have skills found in text |
| JD keyword coverage | 15 % | Fraction of free-text JD keywords found in text |
| TF-IDF cosine similarity | 15 % | Bag-of-words similarity between text and JD description |

The blended score combines three sources. Any absent source has its weight redistributed:

| Source | Default weight |
|--------|---------------|
| CV | 45 % |
| Interview transcript | 30 % |
| Interviewer notes | 25 % |

### Holistic suitability score (step 11)

Pre-generated holistic assessments in `candidates/summary/` provide a `suitability_score` (0–1) based on qualitative review of the full candidate record: CV, transcript, interviewer notes, and inferred performance signals. These are static artifacts and are not recalculated on each run.

---

## Troubleshooting

**`No CV files found`**
Check that your files are in `candidates/cv/` with a `.pdf`, `.docx`, or `.txt` extension.

**`ModuleNotFoundError: No module named 'pipeline_helpers'`**
Run the notebook from the `purple_lens_demo/` directory.

**LLM steps produce rule-based output**
The `OPENAI_API_KEY` environment variable is not set. Set it before launching Jupyter or paste it into Cell 0.

**NLTK resource errors in step 10**
Run `python -m nltk.downloader averaged_perceptron_tagger_eng punkt_tab` once while connected to the internet.
