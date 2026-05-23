# CV Screening Pipeline — Demo

A Jupyter-based data analytics workflow for screening candidates against a job description. The pipeline processes CVs and interview transcripts through ten sequential steps: ingestion, NLP scoring, LLM summarisation, anonymisation, and visualisation.

---

## Repository layout

```
purple_lens_demo/
│
├── demo_pipeline.ipynb        ← main notebook (10 steps, one cell each)
├── pipeline_helpers.py        ← all helper functions imported by the notebook
├── requirements.txt
│
├── data/
│   ├── gold_standard_job.json ← job description (edit or replace with your own)
│   ├── name_dict.json         ← manual name → token map for anonymisation (step 9)
│   ├── skills_taxonomy.json   ← keyword taxonomy used by the legacy pipeline
│   └── job_description/       ← source JD documents (PDF etc.)
│
├── candidates/
│   ├── cv/                    ← place candidate CV files here (.pdf / .docx / .txt)
│   └── transcripts/
│       ├── <candidate_id>/    ← one sub-folder per candidate, named to match CV stem
│       │   ├── interview_1.txt
│       │   └── interview_2.txt
│       └── ...
│
├── output/                    ← auto-created; per-candidate JSON records written here
│
└── cv_pipeline/               ← legacy module (kept for reference)
```

---

## Requirements

- Python 3.10 or later
- An OpenAI API key (optional — every step has a rule-based fallback if no key is set)

---

## Installation

### 1. Clone the project folder

```bash
git clone <your-repo-url>
# The cloned folder IS the project root — no further cd needed
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs: `pymupdf`, `python-docx`, `openai`, `scikit-learn`, `nltk`, `matplotlib`, and `jupyter`.

### 4. (Optional) Set your OpenAI API key

Steps 3 and 7 call an LLM to generate fit summaries and candidate reports. If no key is set the notebook runs entirely offline using rule-based fallbacks.

```bash
export OPENAI_API_KEY="sk-..."   # macOS / Linux
# set OPENAI_API_KEY=sk-...      # Windows cmd
```

Or paste the key directly into the setup cell of the notebook (Cell 0).

---

## Adding your data

### Job description

The file `data/gold_standard_job.json` defines the role being hired for. Edit it directly or replace it with your own file. The expected fields are:

```json
{
  "role_title": "Job Title",
  "description": "Full role description text...",
  "must_have_skills": ["python", "nlp", "llm"],
  "nice_to_have_skills": ["open source", "mentoring"],
  "keywords": ["collaboration", "scalable", "research"]
}
```

### Candidate CVs

Copy CV files into `candidates/cv/`. Supported formats: `.pdf`, `.docx`, `.txt`.

The file stem (name without extension) becomes the candidate's ID throughout the pipeline. For example, `candidates/cv/alice_smith.pdf` will be tracked as `alice_smith`.

### Interview transcripts

Create one sub-folder per candidate inside `candidates/transcripts/`, named to match the candidate ID exactly. Place plain-text `.txt` transcript files inside:

```
candidates/transcripts/
└── alice_smith/
    ├── interview_round_1.txt
    └── interview_round_2.txt
```

All `.txt` files are loaded and concatenated in alphabetical order.

### Name dictionary (step 9)

Edit `data/name_dict.json` to list the real names of your candidates alongside the anonymous token you want to substitute them with. Always include both the full name and any short forms:

```json
{
  "Alice Smith": "CANDIDATE_A",
  "Alice":       "CANDIDATE_A",
  "Bob Jones":   "CANDIDATE_B",
  "Bob":         "CANDIDATE_B"
}
```

Remove the `_comment` placeholder key before running.

---

## Running the notebook

```bash
source .venv/bin/activate
jupyter notebook demo_pipeline.ipynb
```

Then run the cells from top to bottom. Each cell is independent and clearly labelled.

| Cell | Step | What it does |
|------|------|--------------|
| 0 | Setup | Imports, path configuration, API key |
| 1 | Load JD | Reads `data/gold_standard_job.json` and displays it as formatted text |
| 2 | Ingest CVs | Parses all CV files and saves a JSON record per candidate to `output/` |
| 3 | NLP fit + summary | Keyword coverage, TF-IDF cosine similarity, optional LLM fit narrative |
| 4 | Transcripts | Loads and combines interview `.txt` files per candidate |
| 5 | Combined scoring | Blends CV score (60 %) and interview score (40 %) into a ranked leaderboard |
| 6 | Visualise | Keyword coverage heatmap + group-coloured score bar chart |
| 7 | Reports | Structured assessment report per candidate (LLM or rule-based) |
| 8 | Pronoun anonymisation | Regex substitution of all gendered pronouns → gender-neutral forms |
| 9 | Name anonymisation | Regex substitution of listed names using `data/name_dict.json` |
| 10 | Histograms | Adjective frequency distribution + score histogram across all candidates |

All intermediate results are saved to `output/<candidate_id>.json` after each step so you can re-run individual cells without re-running the full pipeline.

---

## Candidate group metadata

Step 6 colour-codes the bar chart by a `group` field on each candidate. Set this in cell 2 after ingestion:

```python
candidates = ingest_all_cvs(CV_DIR, OUTPUT_DIR)

candidates[0]["group"] = "senior"
candidates[1]["group"] = "junior"
candidates[2]["group"] = "external"
```

---

## Key functions in pipeline_helpers.py

Every public function follows a clean signature with typed inputs and outputs. The main ones are:

```
load_job_description(path)                              → dict
ingest_all_cvs(cv_dir, output_dir)                      → list[dict]
process_candidates_fit(candidates, jd, api_key, ...)    → list[dict]
ingest_all_transcripts(candidates, transcripts_dir, ...) → list[dict]
score_all_candidates(candidates, jd, ...)               → list[dict]
plot_keyword_heatmap(candidates, jd)                    → None
plot_candidate_groups(candidates)                       → None
generate_all_reports(candidates, jd, api_key, ...)      → list[dict]
anonymize_pronouns_for_candidates(candidates, ...)      → list[dict]
anonymize_names_for_candidates(candidates, name_dict, .) → list[dict]
plot_adjective_histogram(candidates, top_n=20)          → None
plot_score_histogram(candidates)                        → None
```

Each function is individually importable and can be used outside the notebook.

---

## Scoring methodology

The overall fit score is a weighted composite of four NLP signals:

| Signal | Weight | Description |
|--------|--------|-------------|
| Must-have keyword coverage | 50 % | Fraction of must-have JD skills found in CV text |
| Nice-to-have keyword coverage | 20 % | Fraction of nice-to-have skills found in CV text |
| JD keyword coverage | 15 % | Fraction of free-text JD keywords found in CV text |
| TF-IDF cosine similarity | 15 % | Bag-of-words similarity between CV and JD description |

The blended score in step 5 weights CV (60 %) against interview transcript (40 %). The interview weight drops to zero when no transcript is available.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'pipeline_helpers'`**
Run the notebook from the `purple_lens_demo/` directory, or set `CV_PIPELINE_ROOT` to the project root before starting Jupyter.

**`No CV files found`**
Check that your files are in `candidates/cv/` with a `.pdf`, `.docx`, or `.txt` extension.

**LLM steps produce rule-based output**
The `OPENAI_API_KEY` environment variable is not set. Set it before launching Jupyter or paste it into Cell 0.

**NLTK resource errors in step 10**
The notebook downloads the required NLTK models automatically on first run. If this fails in an offline environment, run `python -m nltk.downloader averaged_perceptron_tagger_eng punkt_tab` once while connected to the internet.
