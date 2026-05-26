"""
pipeline_helpers.py
===================
All helper functions for the 10-step CV screening demo notebook.

Import this module at the top of demo_pipeline.ipynb:

    import sys
    sys.path.insert(0, str(Path.cwd()))
    from pipeline_helpers import *   # or import individual functions

Sections
--------
  STEP 1   – Job description loading & display
  STEP 2   – CV ingestion (PDF / DOCX / TXT) → candidate JSON on disk
  STEP 3   – NLP fit metrics (keyword coverage + TF-IDF cosine) + LLM summary
  STEP 4   – Interview transcript ingestion & combination
  STEP 4c  – Interviewer notes ingestion & structured score parsing
  STEP 5   – Combined candidate scoring (CV + interview + notes vs JD)
  STEP 6   – Keyword heatmap & group bar-chart visualisations
  STEP 7   – Candidate narrative reports (LLM with plain-text fallback)
  STEP 8   – Pronoun anonymisation (pure regex, gender-neutral substitution)
  STEP 9   – Name anonymisation (pure regex, manual dictionary)
  STEP 10  – Adjective & score distribution histograms

Dependencies (see requirements.txt):
    pymupdf, python-docx, openai, matplotlib, scikit-learn, nltk
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

# ── optional imports – guarded at call-time ───────────────────────

try:
    from docx import Document as _DocxDocument
    _DOCX_OK = True
except ImportError:
    _DOCX_OK = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _SKLEARN_OK = True
except ImportError:
    _SKLEARN_OK = False

try:
    import nltk
    from nltk import pos_tag, word_tokenize
    _NLTK_OK = True
except ImportError:
    _NLTK_OK = False

try:
    from openai import OpenAI as _OpenAI
    _OPENAI_OK = True
except ImportError:
    _OPENAI_OK = False



# ══════════════════════════════════════════════════════════════════
# STEP 1 – Job description
# ══════════════════════════════════════════════════════════════════

def load_job_description(path: str | Path) -> dict:
    """
    Load a job-description JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        dict with keys like role_title, description, must_have_skills, etc.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def display_job_description(jd: dict) -> None:
    """
    Render a job-description dict as formatted Markdown in Jupyter.

    Args:
        jd: Job description dict (output of load_job_description).
    """
    lines: list[str] = [f"# {jd.get('role_title', 'Job Description')}"]

    if desc := jd.get("description"):
        lines += ["", "## Description", "", desc]

    if must := jd.get("must_have_skills"):
        lines += ["", "## Must-Have Skills", ""]
        lines += [f"- `{s}`" for s in must]

    if nice := jd.get("nice_to_have_skills"):
        lines += ["", "## Nice-to-Have Skills", ""]
        lines += [f"- `{s}`" for s in nice]

    if kw := jd.get("keywords"):
        lines += ["", "## Keywords", "", ", ".join(f"`{k}`" for k in kw)]

    display(Markdown("\n".join(lines)))


# ══════════════════════════════════════════════════════════════════
# STEP 2 – CV ingestion
# ══════════════════════════════════════════════════════════════════

def _parse_pdf(path: Path) -> str:
    doc = fitz.open(str(path))
    try:
        pages = [page.get_text() for page in doc]
    finally:
        doc.close()
    return "\n".join(pages).strip()


def _parse_docx(path: Path) -> str:
    if not _DOCX_OK:
        raise RuntimeError("python-docx not installed – run: pip install python-docx")
    doc = _DocxDocument(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _parse_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_cv(path: str | Path) -> str:
    """
    Extract plain text from a CV file.

    Args:
        path: Path to a .pdf, .docx, or .txt file.

    Returns:
        Extracted plain-text string.
    """
    p = Path(path)
    ext = p.suffix.lower()
    dispatch = {".pdf": _parse_pdf, ".docx": _parse_docx, ".txt": _parse_txt}
    if ext not in dispatch:
        raise ValueError(f"Unsupported CV format: '{ext}'  (accepted: .pdf, .docx, .txt)")
    return dispatch[ext](p)


def ingest_cv(
    cv_path: str | Path,
    output_dir: str | Path,
    candidate_id: str | None = None,
) -> dict:
    """
    Parse one CV and save a structured JSON record to output_dir.

    Args:
        cv_path:      Path to the source CV file.
        output_dir:   Directory where the JSON record is written.
        candidate_id: Override the id (defaults to the file stem).

    Returns:
        Candidate dict saved to output_dir/{candidate_id}.json.
    """
    cv_path = Path(cv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cid = candidate_id or cv_path.stem
    cv_text = parse_cv(cv_path)

    candidate: dict[str, Any] = {
        "candidate_id":        cid,
        "source_file":         str(cv_path),
        "cv_text":             cv_text,
        "cv_char_len":         len(cv_text),
        # metadata placeholder – fill manually or via a metadata CSV
        "group":               None,
        # populated in subsequent steps
        "fit_scores":          {},
        "fit_summary":         "",
        "interview_text":      "",
        "combined_scores":     {},
        "report":              "",
        "cv_text_anon":        "",
        "interview_text_anon": "",
    }

    out_path = output_dir / f"{cid}.json"
    out_path.write_text(
        json.dumps(candidate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return candidate


def ingest_all_cvs(cv_dir: str | Path, output_dir: str | Path) -> list[dict]:
    """
    Parse every CV in cv_dir (.pdf / .docx / .txt) and save each as JSON.

    Args:
        cv_dir:     Directory containing source CV files.
        output_dir: Directory where per-candidate JSON records are written.

    Returns:
        List of candidate dicts, one per file found.
    """
    cv_dir = Path(cv_dir)
    supported = {".pdf", ".docx", ".txt"}
    paths = sorted(
        [p for p in cv_dir.iterdir() if p.is_file() and p.suffix.lower() in supported],
        key=lambda p: p.name.lower(),
    )
    if not paths:
        print(f"No CV files found in {cv_dir}")
        return []

    candidates: list[dict] = []
    for p in paths:
        cand = ingest_cv(p, output_dir)
        print(f"  ✓  {p.name:<40}  id={cand['candidate_id']}  ({cand['cv_char_len']:,} chars)")
        candidates.append(cand)

    print(f"\nIngested {len(candidates)} CV(s) → {output_dir}")
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 3 – NLP fit metrics + LLM fit summary
# ══════════════════════════════════════════════════════════════════

def _norm(s: str) -> str:
    """Lowercase + collapse whitespace."""
    return re.sub(r"\s+", " ", s.strip().lower())


def _keyword_coverage(text: str, keywords: list[str]) -> tuple[float, list[str], list[str]]:
    """Return (score, matched_list, missed_list) for a keyword set."""
    t = _norm(text)
    matched = [k for k in keywords if _norm(k) in t]
    missed  = [k for k in keywords if _norm(k) not in t]
    score   = len(matched) / len(keywords) if keywords else 1.0
    return round(score, 3), matched, missed


def _tfidf_cosine(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity between two documents. Returns 0.0 if sklearn absent."""
    if not _SKLEARN_OK or not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        mat = vec.fit_transform([text_a, text_b])
        return round(float(cosine_similarity(mat[0:1], mat[1:2])[0][0]), 3)
    except Exception:
        return 0.0


def compute_nlp_fit(cv_text: str, jd: dict) -> dict:
    """
    Rule-based NLP fit metrics between a CV and a job description.

    Metrics computed:
        must_coverage    – fraction of must-have skills found in CV text
        nice_coverage    – fraction of nice-to-have skills found in CV text
        keyword_coverage – fraction of JD keywords found in CV text
        tfidf_cosine     – TF-IDF cosine similarity (CV vs JD description)
        overall_fit      – weighted composite (0–1)

    Args:
        cv_text: Plain-text CV content.
        jd:      Job description dict (output of load_job_description).

    Returns:
        Dict of scores plus matched / missed keyword lists.
    """
    must_kw  = jd.get("must_have_skills", [])
    nice_kw  = jd.get("nice_to_have_skills", [])
    kw_list  = [str(k) for k in jd.get("keywords", [])]
    jd_desc  = jd.get("description", "")

    must_score,  must_hit,  must_miss  = _keyword_coverage(cv_text, must_kw)
    nice_score,  nice_hit,  _          = _keyword_coverage(cv_text, nice_kw)
    kw_score,    kw_hit,    _          = _keyword_coverage(cv_text, kw_list)
    cosine = _tfidf_cosine(cv_text, jd_desc)

    overall = round(
        0.50 * must_score + 0.20 * nice_score + 0.15 * kw_score + 0.15 * cosine, 3
    )

    return {
        "must_coverage":    must_score,
        "nice_coverage":    nice_score,
        "keyword_coverage": kw_score,
        "tfidf_cosine":     cosine,
        "overall_fit":      overall,
        "matched_must":     must_hit,
        "missed_must":      must_miss,
        "matched_nice":     nice_hit,
        "matched_keywords": kw_hit,
    }


def generate_fit_summary(
    cv_text: str,
    fit_scores: dict,
    jd: dict,
    api_key: str = "",
) -> str:
    """
    Produce a narrative fit summary for one CV vs a JD.
    Uses the OpenAI API when an api_key is available; falls back to a
    structured text summary built from the NLP scores.

    Args:
        cv_text:    Plain-text CV.
        fit_scores: Output of compute_nlp_fit.
        jd:         Job description dict.
        api_key:    OpenAI API key (or set OPENAI_API_KEY env var).

    Returns:
        Fit summary string.
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    metrics_block = (
        f"Overall fit: {fit_scores['overall_fit']:.0%}\n"
        f"Must-have coverage: {fit_scores['must_coverage']:.0%} "
        f"(missed: {', '.join(fit_scores['missed_must']) or 'none'})\n"
        f"Nice-to-have coverage: {fit_scores['nice_coverage']:.0%}\n"
        f"TF-IDF cosine vs JD: {fit_scores['tfidf_cosine']:.3f}"
    )

    if api_key and _OPENAI_OK:
        client = _OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior recruiter. Given a CV and job description, "
                        "write a concise 3–5 sentence fit summary for a hiring panel. "
                        "Be specific about strengths and gaps. Reference exact skill names."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Role: {jd.get('role_title', '')}\n"
                        f"JD (excerpt): {jd.get('description', '')[:1500]}\n\n"
                        f"NLP fit metrics:\n{metrics_block}\n\n"
                        f"CV (first 3000 chars):\n{cv_text[:3000]}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=350,
        )
        return (resp.choices[0].message.content or "").strip()

    # Plain-text fallback
    lines = [
        f"Role: {jd.get('role_title', 'N/A')}",
        f"Overall fit: {fit_scores['overall_fit']:.0%}",
        f"Must-have coverage: {fit_scores['must_coverage']:.0%}",
        f"Matched: {', '.join(fit_scores['matched_must']) or 'none'}",
        f"Gaps:    {', '.join(fit_scores['missed_must']) or 'none'}",
    ]
    return "\n".join(f"• {ln}" for ln in lines)


def process_candidates_fit(
    candidates: list[dict],
    jd: dict,
    api_key: str = "",
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Run compute_nlp_fit + generate_fit_summary for every candidate.

    Mutates each candidate dict in-place, updating 'fit_scores' and 'fit_summary'.
    Optionally persists updated JSON to output_dir.

    Args:
        candidates: List of candidate dicts (output of ingest_all_cvs).
        jd:         Job description dict.
        api_key:    OpenAI API key (optional).
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        scores  = compute_nlp_fit(cand["cv_text"], jd)
        summary = generate_fit_summary(cand["cv_text"], scores, jd, api_key)
        cand["fit_scores"]  = scores
        cand["fit_summary"] = summary
        print(
            f"  {cand['candidate_id']:<30}  "
            f"overall={scores['overall_fit']:.0%}  "
            f"must={scores['must_coverage']:.0%}  "
            f"cosine={scores['tfidf_cosine']:.3f}"
        )
        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 4 – Interview transcript ingestion
# ══════════════════════════════════════════════════════════════════

def load_candidate_transcripts(
    transcripts_dir: str | Path,
    candidate_id: str,
) -> list[str]:
    """
    Load all .txt transcript files for one candidate.

    Expected layout: transcripts_dir / candidate_id / *.txt

    Args:
        transcripts_dir: Root folder containing per-candidate sub-folders.
        candidate_id:    Sub-folder name matching the candidate's id.

    Returns:
        List of transcript strings, one per file, sorted by filename.
    """
    folder = Path(transcripts_dir) / candidate_id
    if not folder.is_dir():
        return []
    return [
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(folder.glob("*.txt"))
    ]


def combine_transcripts(transcripts: list[str]) -> str:
    """
    Concatenate multiple transcript strings with a visible separator.

    Args:
        transcripts: List of transcript text strings.

    Returns:
        Single combined string.
    """
    return "\n\n---\n\n".join(transcripts)


def ingest_all_transcripts(
    candidates: list[dict],
    transcripts_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Load and combine interview transcripts for every candidate.

    Mutates each candidate dict in-place, updating 'interview_text'.

    Args:
        candidates:      List of candidate dicts.
        transcripts_dir: Root folder of per-candidate transcript sub-folders.
        output_dir:      If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        parts    = load_candidate_transcripts(transcripts_dir, cand["candidate_id"])
        combined = combine_transcripts(parts)
        cand["interview_text"] = combined
        print(
            f"  {cand['candidate_id']:<30}  "
            f"transcripts: {len(parts)}  ({len(combined):,} chars)"
        )
        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 4c – Interviewer notes ingestion & structured score parsing
# ══════════════════════════════════════════════════════════════════

# Expected folder: candidates/notes/<candidate_id>/interviewer_notes.txt
# See data/notes_template.txt for the required file format.

# Regex patterns for parsing the structured score block
_NOTES_SCORE_PATTERNS: dict[str, re.Pattern] = {
    "technical_depth":  re.compile(r"Technical depth\s*:\s*(\d(?:\.\d+)?)\s*/\s*5", re.IGNORECASE),
    "communication":    re.compile(r"Communication\s*:\s*(\d(?:\.\d+)?)\s*/\s*5",    re.IGNORECASE),
    "problem_solving":  re.compile(r"Problem solving\s*:\s*(\d(?:\.\d+)?)\s*/\s*5",  re.IGNORECASE),
    "culture_fit":      re.compile(r"Culture fit\s*:\s*(\d(?:\.\d+)?)\s*/\s*5",      re.IGNORECASE),
    "genai_readiness":  re.compile(r"GenAI readiness\s*:\s*(\d(?:\.\d+)?)\s*/\s*5",  re.IGNORECASE),
}
_NOTES_RECOMMEND_PATTERN = re.compile(
    r"\[x\]\s*(Proceed to next round|Hold for consideration|Do not proceed)",
    re.IGNORECASE,
)
_RECOMMENDATION_VALUES = {
    "proceed to next round": 1.0,
    "hold for consideration": 0.5,
    "do not proceed": 0.0,
}


def load_interviewer_notes(notes_dir: str | Path, candidate_id: str) -> str:
    """
    Load the interviewer notes file for one candidate.

    Expected path: notes_dir / candidate_id / interviewer_notes.txt

    Args:
        notes_dir:    Root folder containing per-candidate notes sub-folders.
        candidate_id: Sub-folder name matching the candidate's id.

    Returns:
        Raw notes text, or empty string if file does not exist.
    """
    path = Path(notes_dir) / candidate_id / "interviewer_notes.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def parse_notes_scores(notes_text: str) -> dict:
    """
    Extract structured scores and recommendation from interviewer notes text.

    Expects the format defined in data/notes_template.txt:
        Technical depth:    X/5
        Communication:      X/5
        Problem solving:    X/5
        Culture fit:        X/5
        GenAI readiness:    X/5
        [x] Proceed to next round | Hold for consideration | Do not proceed

    Args:
        notes_text: Raw content of an interviewer_notes.txt file.

    Returns:
        Dict with keys: technical_depth, communication, problem_solving,
        culture_fit, genai_readiness (each 0–1), recommendation_label,
        recommendation_score (0–1), notes_overall (weighted mean, 0–1),
        complete (True if all 5 dimensions were filled).
    """
    if not notes_text.strip():
        return {}

    dim_scores: dict[str, float] = {}
    for key, pat in _NOTES_SCORE_PATTERNS.items():
        m = pat.search(notes_text)
        if m:
            raw = float(m.group(1))
            dim_scores[key] = round(min(raw, 5.0) / 5.0, 3)

    rec_label = ""
    rec_score = 0.5  # default: neutral if not filled in
    m = _NOTES_RECOMMEND_PATTERN.search(notes_text)
    if m:
        rec_label = m.group(1)
        rec_score = _RECOMMENDATION_VALUES.get(rec_label.lower(), 0.5)

    complete = len(dim_scores) == 5

    # Weighted average of dimensions:
    # technical_depth and problem_solving carry more weight for a DS role
    dim_weights = {
        "technical_depth": 0.30,
        "problem_solving":  0.25,
        "genai_readiness":  0.20,
        "communication":    0.15,
        "culture_fit":      0.10,
    }
    if complete:
        notes_overall = round(
            sum(dim_scores[k] * dim_weights[k] for k in dim_weights), 3
        )
    elif dim_scores:
        # Partial fill: simple mean of available dimensions
        notes_overall = round(sum(dim_scores.values()) / len(dim_scores), 3)
    else:
        notes_overall = None

    return {
        **dim_scores,
        "recommendation_label": rec_label,
        "recommendation_score": rec_score,
        "notes_overall":        notes_overall,
        "complete":             complete,
    }


def ingest_all_notes(
    candidates: list[dict],
    notes_dir: str | Path,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Load and parse interviewer notes for every candidate.

    Mutates each candidate dict in-place, updating 'interviewer_notes_text'
    and 'notes_scores'.

    Args:
        candidates: List of candidate dicts.
        notes_dir:  Root folder of per-candidate notes sub-folders.
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        raw   = load_interviewer_notes(notes_dir, cand["candidate_id"])
        scores = parse_notes_scores(raw)
        cand["interviewer_notes_text"] = raw
        cand["notes_scores"]           = scores

        if scores:
            overall_str = (
                f"{scores['notes_overall']:.0%}" if scores.get("notes_overall") is not None
                else "incomplete"
            )
            rec = scores.get("recommendation_label") or "not filled"
            print(
                f"  {cand['candidate_id']:<30}  "
                f"notes_overall={overall_str}  "
                f"recommendation='{rec}'"
            )
        else:
            print(f"  {cand['candidate_id']:<30}  no notes file found")

        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 5 – Combined candidate scoring (CV + interview + notes)
# ══════════════════════════════════════════════════════════════════

# Default source weights — must sum to 1.0.
# Notes weight is redistributed proportionally when notes are absent.
_DEFAULT_WEIGHTS = {
    "cv":        0.45,
    "interview": 0.30,
    "notes":     0.25,
}


def score_candidate(
    cv_text: str,
    interview_text: str,
    jd: dict,
    notes_scores: dict | None = None,
    weights: dict | None = None,
) -> dict:
    """
    Score a single candidate using CV, interview transcript, and interviewer notes.

    When a source is absent its weight is redistributed proportionally across
    the remaining sources so the total always sums to 1.0.

    Default weights (all sources present): CV 45 %, Interview 30 %, Notes 25 %.

    Args:
        cv_text:        Plain-text CV.
        interview_text: Combined interview transcript (may be empty).
        jd:             Job description dict.
        notes_scores:   Output of parse_notes_scores (may be None or empty).
        weights:        Override dict with keys 'cv', 'interview', 'notes'.

    Returns:
        Dict with cv_scores, interview_scores, notes_scores, source_weights,
        and blended_fit (0–1).
    """
    w = dict(_DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)

    cv_scores = compute_nlp_fit(cv_text, jd)

    iv_scores: dict = {}
    if interview_text.strip():
        iv_scores = compute_nlp_fit(interview_text, jd)

    notes_overall: float | None = None
    if notes_scores and notes_scores.get("notes_overall") is not None:
        notes_overall = notes_scores["notes_overall"]

    # Determine which sources are active and rescale weights
    active: dict[str, float] = {"cv": cv_scores["overall_fit"]}
    if iv_scores:
        active["interview"] = iv_scores["overall_fit"]
    if notes_overall is not None:
        active["notes"] = notes_overall

    raw_weight_sum = sum(w[k] for k in active)
    scaled = {k: w[k] / raw_weight_sum for k in active}

    blended_fit = round(sum(scaled[k] * v for k, v in active.items()), 3)

    return {
        "cv_scores":        cv_scores,
        "interview_scores": iv_scores,
        "notes_scores":     notes_scores or {},
        "source_weights":   scaled,
        "blended_fit":      blended_fit,
    }


def score_all_candidates(
    candidates: list[dict],
    jd: dict,
    weights: dict | None = None,
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Score all candidates and sort them by blended fit (descending).

    Uses CV, interview transcript, and interviewer notes when available.
    Mutates each candidate dict in-place, updating 'combined_scores'.

    Args:
        candidates: List of candidate dicts (after steps 3, 4, and 4c).
        jd:         Job description dict.
        weights:    Optional weight override dict with keys 'cv', 'interview', 'notes'.
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, sorted by blended_fit descending.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        scores = score_candidate(
            cv_text        = cand["cv_text"],
            interview_text = cand.get("interview_text", ""),
            jd             = jd,
            notes_scores   = cand.get("notes_scores") or None,
            weights        = weights,
        )
        cand["combined_scores"] = scores

        iv_str = (
            f"iv={scores['interview_scores']['overall_fit']:.0%}"
            if scores["interview_scores"] else "iv=n/a"
        )
        ns = scores["notes_scores"]
        notes_str = (
            f"notes={ns['notes_overall']:.0%}"
            if ns and ns.get("notes_overall") is not None else "notes=n/a"
        )
        sw = scores["source_weights"]
        weights_str = " | ".join(f"{k}={v:.0%}" for k, v in sw.items())
        print(
            f"  {cand['candidate_id']:<30}  "
            f"blended={scores['blended_fit']:.0%}  "
            f"cv={scores['cv_scores']['overall_fit']:.0%}  "
            f"{iv_str}  {notes_str}  [{weights_str}]"
        )
        if output_dir:
            _save_candidate(cand, output_dir)

    candidates.sort(key=lambda c: c["combined_scores"]["blended_fit"], reverse=True)
    print("\nLeaderboard:")
    for rank, cand in enumerate(candidates, 1):
        ns = cand["combined_scores"]["notes_scores"]
        rec = ns.get("recommendation_label", "") if ns else ""
        rec_str = f"  [{rec}]" if rec else ""
        print(
            f"  #{rank:<3} {cand['candidate_id']:<30}  "
            f"{cand['combined_scores']['blended_fit']:.0%}{rec_str}"
        )
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 6 – Visualisations (keyword heatmap + group bar chart)
# ══════════════════════════════════════════════════════════════════

def plot_keyword_heatmap(
    candidates: list[dict],
    jd: dict,
    figsize: tuple[int, int] = (13, 6),
) -> None:
    """
    Heatmap: rows = candidates, columns = must-have + nice-to-have JD keywords.
    Green = present in CV + interview text, red = absent.

    Args:
        candidates: List of candidate dicts (need cv_text, interview_text).
        jd:         Job description dict.
        figsize:    Matplotlib figure size.
    """
    must_kw = jd.get("must_have_skills", [])
    nice_kw = jd.get("nice_to_have_skills", [])
    all_kw  = must_kw + nice_kw
    n_must  = len(must_kw)

    ids    = [c["candidate_id"] for c in candidates]
    matrix = np.zeros((len(candidates), len(all_kw)))

    for i, cand in enumerate(candidates):
        blob = _norm(cand.get("cv_text", "") + " " + cand.get("interview_text", ""))
        for j, kw in enumerate(all_kw):
            matrix[i, j] = 1.0 if _norm(kw) in blob else 0.0

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(all_kw)))
    ax.set_xticklabels(all_kw, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(ids, fontsize=10)

    if n_must and n_must < len(all_kw):
        ax.axvline(x=n_must - 0.5, color="black", linewidth=2, linestyle="--")

    plt.colorbar(im, ax=ax, fraction=0.03, label="Keyword present")
    ax.set_title("Keyword Coverage per Candidate  (| = must-have / nice-to-have boundary)",
                 fontsize=12, pad=14)
    plt.tight_layout()
    plt.show()


def plot_candidate_groups(
    candidates: list[dict],
    figsize: tuple[int, int] = (9, 5),
) -> None:
    """
    Horizontal bar chart of blended fit scores, colour-coded by candidate 'group' metadata.

    Set candidate['group'] to a string label (e.g. 'junior', 'senior', 'external')
    before calling this function.  Ungrouped candidates are shown as 'unassigned'.

    Args:
        candidates: List of candidate dicts (need combined_scores or fit_scores).
        figsize:    Matplotlib figure size.
    """
    ids    = [c["candidate_id"] for c in candidates]
    scores = [
        c.get("combined_scores", {}).get("blended_fit",
        c.get("fit_scores", {}).get("overall_fit", 0.0))
        for c in candidates
    ]
    groups = [c.get("group") or "unassigned" for c in candidates]

    unique = sorted(set(groups))
    palette   = plt.get_cmap("Set2")
    color_map = {g: palette(i / max(len(unique) - 1, 1)) for i, g in enumerate(unique)}
    colors    = [color_map[g] for g in groups]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(ids, scores, color=colors, edgecolor="white")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Blended Fit Score (0 – 1)")
    ax.set_title("Candidate Scores by Group")
    ax.axvline(x=0.5, color="grey", linestyle="--", linewidth=0.8, label="Threshold 0.5")

    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map[g]) for g in unique]
    ax.legend(handles, unique, title="Group", loc="lower right")

    for bar, score in zip(bars, scores):
        ax.text(
            score + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{score:.0%}", va="center", fontsize=9,
        )

    plt.tight_layout()
    plt.show()


# ══════════════════════════════════════════════════════════════════
# STEP 7 – Candidate narrative reports
# ══════════════════════════════════════════════════════════════════

def generate_candidate_report(
    candidate: dict,
    jd: dict,
    api_key: str = "",
) -> str:
    """
    Produce a structured assessment report for one candidate.
    Uses LLM when api_key is available; falls back to a plain-text template.

    Args:
        candidate: Candidate dict (populated through step 5 at minimum).
        jd:        Job description dict.
        api_key:   OpenAI API key (or set OPENAI_API_KEY env var).

    Returns:
        Report string (Markdown-formatted when LLM is used).
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    scores   = candidate.get("combined_scores", {})
    cv_fit   = scores.get("cv_scores", candidate.get("fit_scores", {}))
    blended  = scores.get("blended_fit", cv_fit.get("overall_fit", 0.0))
    matched  = cv_fit.get("matched_must", [])
    missed   = cv_fit.get("missed_must", [])

    context = (
        f"Candidate: {candidate['candidate_id']}\n"
        f"Role: {jd.get('role_title', '')}\n"
        f"Blended fit score: {blended:.0%}\n"
        f"Must-have skills MATCHED: {', '.join(matched) or 'none'}\n"
        f"Must-have skills MISSING: {', '.join(missed) or 'none'}\n"
        f"Fit summary: {candidate.get('fit_summary', '')}\n"
    )

    if api_key and _OPENAI_OK:
        client = _OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write structured candidate assessment reports for hiring managers. "
                        "Format your response with exactly these sections:\n"
                        "**Overall Assessment** (2–3 sentences)\n"
                        "**Strengths** (3 bullet points)\n"
                        "**Gaps** (2 bullet points)\n"
                        "**Recommendation** (1 sentence)\n"
                        "Reference specific JD criteria by name. Be direct and factual."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{context}\n\n"
                        f"CV (first 2500 chars):\n{candidate.get('cv_text','')[:2500]}\n\n"
                        f"Interview (first 1500 chars):\n{candidate.get('interview_text','')[:1500]}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=500,
        )
        return (resp.choices[0].message.content or "").strip()

    # Plain-text fallback
    return "\n".join([
        f"## Candidate Report: {candidate['candidate_id']}",
        f"**Role**: {jd.get('role_title', '')}",
        f"**Blended fit**: {blended:.0%}",
        "",
        f"**Strengths (matched must-have):** {', '.join(matched) or 'none'}",
        f"**Gaps (missing must-have):**      {', '.join(missed) or 'none'}",
        "",
        candidate.get("fit_summary", ""),
    ])


def generate_all_reports(
    candidates: list[dict],
    jd: dict,
    api_key: str = "",
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Generate assessment reports for all candidates.

    Mutates each candidate dict in-place, updating 'report'.

    Args:
        candidates: List of candidate dicts.
        jd:         Job description dict.
        api_key:    OpenAI API key (optional).
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        cand["report"] = generate_candidate_report(cand, jd, api_key)
        print(f"  ✓  {cand['candidate_id']}")
        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 8 – Pronoun anonymisation  (pure regex)
# ══════════════════════════════════════════════════════════════════

# Ordered substitution rules: (compiled pattern, replacement)
# 'her' is context-sensitive: followed by a word → possessive → "their";
# otherwise (end of clause / punctuation) → object → "them".
_PRONOUN_RULES: list[tuple[re.Pattern, str]] = [p for p in [
    # --- subject pronouns ---
    (re.compile(r"\bShe\b"),      "They"),
    (re.compile(r"\bHe\b"),       "They"),
    (re.compile(r"\bshe\b"),      "they"),
    (re.compile(r"\bhe\b"),       "they"),
    # --- possessive determiners (followed by a word) ---
    (re.compile(r"\bHer\b(?=\s+\w)"),  "Their"),
    (re.compile(r"\bHis\b"),           "Their"),
    (re.compile(r"\bher\b(?=\s+\w)"),  "their"),
    (re.compile(r"\bhis\b"),           "their"),
    # --- object pronouns ---
    (re.compile(r"\bHer\b"),      "Them"),
    (re.compile(r"\bHim\b"),      "Them"),
    (re.compile(r"\bher\b"),      "them"),
    (re.compile(r"\bhim\b"),      "them"),
    # --- possessive pronouns ---
    (re.compile(r"\bHers\b"),     "Theirs"),
    (re.compile(r"\bhers\b"),     "theirs"),
    # --- reflexive ---
    (re.compile(r"\bHerself\b"),  "Themselves"),
    (re.compile(r"\bHimself\b"),  "Themselves"),
    (re.compile(r"\bherself\b"),  "themselves"),
    (re.compile(r"\bhimself\b"),  "themselves"),
]]


def substitute_pronouns(text: str) -> str:
    """
    Replace all gendered pronouns with gender-neutral equivalents using regex.

    Note: 'her' is ambiguous (object vs possessive); this function infers the
    role by checking whether 'her' is followed by another word (→ possessive
    → 'their') or not (→ object → 'them').  Edge cases may require manual review.

    Args:
        text: Input string (CV or interview transcript).

    Returns:
        Anonymised string with gender-neutral pronouns.
    """
    for pattern, replacement in _PRONOUN_RULES:
        text = pattern.sub(replacement, text)
    return text


def anonymize_pronouns_for_candidates(
    candidates: list[dict],
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Apply substitute_pronouns to cv_text and interview_text for every candidate.

    Stores results in 'cv_text_anon' and 'interview_text_anon'.

    Args:
        candidates: List of candidate dicts.
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        cand["cv_text_anon"]        = substitute_pronouns(cand.get("cv_text", ""))
        cand["interview_text_anon"] = substitute_pronouns(cand.get("interview_text", ""))
        print(f"  ✓  {cand['candidate_id']} – pronouns neutralised")
        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 9 – Name anonymisation  (pure regex + manual dictionary)
# ══════════════════════════════════════════════════════════════════

def load_name_dictionary(path: str | Path) -> dict[str, str]:
    """
    Load a name → token mapping from a JSON file.

    Expected format::

        {
          "Alice Johnson": "CANDIDATE_A",
          "Alice":         "CANDIDATE_A",
          "Bob Smith":     "CANDIDATE_B",
          "Bob":           "CANDIDATE_B"
        }

    Longer names should be listed alongside shorter variants so that
    multi-word names are replaced before single tokens.

    Args:
        path: Path to the JSON file.

    Returns:
        Dict mapping real names to anonymised tokens.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def substitute_names(text: str, name_dict: dict[str, str]) -> str:
    """
    Replace every name in name_dict with its anonymised token.

    Longer names are processed first to prevent partial-match collisions
    (e.g. "Alice Johnson" is replaced before "Alice").
    Matching is case-insensitive and uses whole-word boundaries.

    Args:
        text:      Input string.
        name_dict: Mapping of real names → replacement tokens.

    Returns:
        String with all listed names replaced.
    """
    for name, token in sorted(name_dict.items(), key=lambda x: len(x[0]), reverse=True):
        pattern = re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
        text = pattern.sub(token, text)
    return text


def anonymize_names_for_candidates(
    candidates: list[dict],
    name_dict: dict[str, str],
    output_dir: str | Path | None = None,
) -> list[dict]:
    """
    Apply substitute_names to cv_text_anon and interview_text_anon for every candidate.

    Operates on the already pronoun-anonymised fields when available,
    falling back to the original text fields if step 8 was skipped.

    Args:
        candidates: List of candidate dicts.
        name_dict:  Output of load_name_dictionary.
        output_dir: If provided, saves updated JSON records here.

    Returns:
        The same list, mutated in-place.
    """
    output_dir = Path(output_dir) if output_dir else None
    for cand in candidates:
        src_cv = cand.get("cv_text_anon") or cand.get("cv_text", "")
        src_iv = cand.get("interview_text_anon") or cand.get("interview_text", "")
        cand["cv_text_anon"]        = substitute_names(src_cv, name_dict)
        cand["interview_text_anon"] = substitute_names(src_iv, name_dict)
        print(f"  ✓  {cand['candidate_id']} – names substituted")
        if output_dir:
            _save_candidate(cand, output_dir)
    return candidates


# ══════════════════════════════════════════════════════════════════
# STEP 10 – Adjective & score distribution histograms
# ══════════════════════════════════════════════════════════════════

# Curated regex wordlist of adjectives common in CVs / interview transcripts
_ADJ_REGEX = re.compile(
    r"\b(?:"
    r"strong|experienced|skilled|senior|junior|expert|excellent|good|great|"
    r"advanced|proficient|collaborative|technical|analytical|creative|innovative|"
    r"strategic|dynamic|motivated|passionate|dedicated|reliable|effective|"
    r"efficient|flexible|adaptable|diverse|complex|critical|significant|"
    r"substantial|extensive|broad|deep|detailed|clear|successful|proven|"
    r"demonstrated|outstanding|exceptional|hands.on|results.driven|"
    r"self.starter|cross.functional|independent|organised|organized|"
    r"meticulous|pragmatic|versatile|proactive|ambitious|confident|"
    r"communicative|empathetic|leadership|interpersonal"
    r")\b",
    re.IGNORECASE,
)


def extract_adjectives(text: str) -> list[str]:
    """
    Extract adjective tokens from text.

    Strategy: NLTK POS tagging (JJ/JJR/JJS tags) when NLTK is installed;
    falls back to a curated regex wordlist otherwise.

    Args:
        text: Plain-text string to analyse.

    Returns:
        List of adjective strings (lowercased, may include duplicates).
    """
    if _NLTK_OK:
        try:
            for resource in ("averaged_perceptron_tagger_eng", "punkt_tab"):
                nltk.download(resource, quiet=True)
            tokens = word_tokenize(text)
            tagged = pos_tag(tokens)
            return [w.lower() for w, tag in tagged if tag.startswith("JJ")]
        except Exception:
            pass  # fall through to regex
    return [m.group(0).lower() for m in _ADJ_REGEX.finditer(text)]


def plot_adjective_histogram(
    candidates: list[dict],
    top_n: int = 20,
    figsize: tuple[int, int] = (13, 5),
) -> None:
    """
    Stacked bar chart of the top-N adjectives across all candidates.

    Uses the anonymised text fields (cv_text_anon / interview_text_anon) when
    available, falling back to the originals.

    Args:
        candidates: List of candidate dicts.
        top_n:      Number of most-frequent adjectives to show.
        figsize:    Matplotlib figure size.
    """
    per_cand: dict[str, Counter] = {}
    for cand in candidates:
        blob = (
            (cand.get("cv_text_anon") or cand.get("cv_text", ""))
            + " "
            + (cand.get("interview_text_anon") or cand.get("interview_text", ""))
        )
        per_cand[cand["candidate_id"]] = Counter(extract_adjectives(blob))

    total = Counter()
    for cnt in per_cand.values():
        total.update(cnt)
    top_terms = [t for t, _ in total.most_common(top_n)]

    if not top_terms:
        print("No adjectives found in candidate texts.")
        return

    ids     = [c["candidate_id"] for c in candidates]
    palette = plt.get_cmap("tab20")
    x       = np.arange(len(top_terms))
    bottom  = np.zeros(len(top_terms))

    fig, ax = plt.subplots(figsize=figsize)
    for i, cid in enumerate(ids):
        counts = np.array([per_cand[cid].get(t, 0) for t in top_terms], dtype=float)
        ax.bar(x, counts, bottom=bottom, label=cid,
               color=palette(i / max(len(ids) - 1, 1)))
        bottom += counts

    ax.set_xticks(x)
    ax.set_xticklabels(top_terms, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Frequency")
    ax.set_title(f"Top {top_n} Adjectives Across Candidates  (CV + Interview, anonymised)")
    ax.legend(title="Candidate", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_score_histogram(
    candidates: list[dict],
    figsize: tuple[int, int] = (9, 4),
) -> None:
    """
    Bar chart of blended fit scores for all candidates.

    Args:
        candidates: List of candidate dicts (should have combined_scores).
        figsize:    Matplotlib figure size.
    """
    ids    = [c["candidate_id"] for c in candidates]
    scores = [
        c.get("combined_scores", {}).get("blended_fit",
        c.get("fit_scores", {}).get("overall_fit", 0.0))
        for c in candidates
    ]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(ids, scores, color="steelblue", edgecolor="white")
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Blended Fit Score (0 – 1)")
    ax.set_title("Candidate Score Distribution")
    ax.axhline(y=0.5, color="tomato", linestyle="--", linewidth=1, label="Threshold 0.5")
    ax.legend()

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2, score + 0.02,
            f"{score:.0%}", ha="center", fontsize=9,
        )
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()


# ══════════════════════════════════════════════════════════════════
# Internal utilities
# ══════════════════════════════════════════════════════════════════

def _save_candidate(candidate: dict, output_dir: Path) -> None:
    """Persist a candidate dict to output_dir / {candidate_id}.json."""
    out = output_dir / f"{candidate['candidate_id']}.json"
    out.write_text(json.dumps(candidate, indent=2, ensure_ascii=False), encoding="utf-8")
