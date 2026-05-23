from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _normalize_token(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_taxonomy(path: str | Path) -> dict[str, list[str]]:
    raw = Path(path).read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return {str(k): [str(x) for x in v] for k, v in data.items()}


def categorize_skills(cv_text: str, taxonomy: dict[str, list[str]]) -> dict[str, Any]:
    """Map CV text to taxonomy categories via phrase matching (word-boundary aware where possible)."""
    text = _normalize_token(cv_text)
    text_for_substring = text.replace("\n", " ")

    matched_phrases: set[str] = set()
    by_category: dict[str, list[str]] = {cat: [] for cat in taxonomy}

    for category, phrases in taxonomy.items():
        for phrase in phrases:
            p = _normalize_token(phrase)
            if len(p.split()) == 1:
                if re.search(rf"\b{re.escape(p)}\b", text):
                    matched_phrases.add(p)
                    by_category[category].append(p)
            else:
                if p in text_for_substring:
                    matched_phrases.add(p)
                    by_category[category].append(p)

    for cat in by_category:
        by_category[cat] = sorted(set(by_category[cat]))

    return {
        "by_category": by_category,
        "flat_skills": sorted(matched_phrases),
    }
