from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_gold(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    u = a | b
    if not u:
        return 0.0
    return len(a & b) / len(u)


def _keyword_hits(text: str, keywords: list[str]) -> tuple[int, list[str]]:
    t = _normalize(text)
    hits = [k for k in keywords if _normalize(k) in t]
    return len(hits), hits


def score_against_job(
    cv_text: str,
    skills_payload: dict[str, Any],
    summary: str,
    gold_path: str | Path,
) -> dict[str, Any]:
    """Rule-based fit score vs gold job JSON (skills, keywords)."""
    gold = _load_gold(gold_path)
    flat = set(skills_payload.get("flat_skills", []))
    must = {_normalize(x) for x in gold.get("must_have_skills", [])}
    nice = {_normalize(x) for x in gold.get("nice_to_have_skills", [])}
    desc = gold.get("description", "")
    keywords = [str(k) for k in gold.get("keywords", [])]

    # Treat short phrases as present if substring in CV or summary (normalized)
    blob = _normalize(cv_text + "\n" + summary)

    def phrase_match(phrase: str) -> bool:
        p = _normalize(phrase)
        return p in blob or any(p in s for s in flat)

    must_hits = {p for p in must if phrase_match(p)}
    nice_hits = {p for p in nice if phrase_match(p)}

    must_score = len(must_hits) / len(must) if must else 1.0
    nice_score = len(nice_hits) / len(nice) if nice else 1.0
    jac = _jaccard(flat, must | nice)

    kw_count, kw_list = _keyword_hits(blob, keywords)
    kw_score = kw_count / len(keywords) if keywords else 1.0

    # Weighted composite (must-have dominant)
    overall = 0.55 * must_score + 0.2 * nice_score + 0.15 * jac + 0.1 * kw_score
    overall = round(min(1.0, overall), 3)

    return {
        "overall_fit_0_1": overall,
        "must_have_coverage": round(must_score, 3),
        "nice_to_have_coverage": round(nice_score, 3),
        "skill_overlap_jaccard": round(jac, 3),
        "keyword_coverage": round(kw_score, 3),
        "matched_must_have": sorted(must_hits),
        "matched_nice_to_have": sorted(nice_hits),
        "matched_keywords": kw_list,
        "missed_must_have": sorted(must - must_hits),
    }
