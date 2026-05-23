from __future__ import annotations

from pathlib import Path
from typing import Any

from cv_pipeline.pdf_extract import load_cv_text
from cv_pipeline.score import score_against_job
from cv_pipeline.skills import categorize_skills, load_taxonomy
from cv_pipeline.summarize import summarize_cv


def run_pipeline(
    cv_path: str | Path,
    gold_job_path: str | Path,
    taxonomy_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    End-to-end: PDF/TXT → skills → summary → score vs gold job.
    """
    root = Path(__file__).resolve().parents[1]
    tax_path = Path(taxonomy_path) if taxonomy_path else root / "data" / "skills_taxonomy.json"

    raw_text = load_cv_text(cv_path)
    taxonomy = load_taxonomy(tax_path)
    skills = categorize_skills(raw_text, taxonomy)
    summary = summarize_cv(raw_text, skills)
    scoring = score_against_job(raw_text, skills, summary, gold_job_path)

    return {
        "source": str(cv_path),
        "extracted_char_len": len(raw_text),
        "skills": skills,
        "summary": summary,
        "score": scoring,
    }
