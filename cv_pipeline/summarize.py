from __future__ import annotations

import os
from typing import Any

from openai import OpenAI


def summarize_cv(cv_text: str, skills_payload: dict[str, Any], max_chars: int = 12000) -> str:
    """Short professional summary; uses OpenAI when OPENAI_API_KEY is set, else heuristic."""
    api_key = os.environ.get("OPENAI_API_KEY")
    clipped = cv_text[:max_chars]
    skill_line = ", ".join(skills_payload.get("flat_skills", [])) or "(none detected)"

    if api_key:
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": "You summarize CVs for recruiters in 3-5 tight bullets. No fluff; facts only.",
                },
                {
                    "role": "user",
                    "content": f"Detected skills (may be incomplete): {skill_line}\n\nCV text:\n{clipped}",
                },
            ],
            temperature=0.2,
            max_tokens=400,
        )
        return (resp.choices[0].message.content or "").strip()

    # Heuristic fallback: first non-empty lines + skill recap
    lines = [ln.strip() for ln in clipped.splitlines() if ln.strip()]
    headline = lines[0] if lines else "Candidate"
    body = lines[1:6]
    bullets = [f"• {headline}"]
    bullets.extend(f"• {b[:200]}" for b in body if b)
    bullets.append(f"• Skills signal: {skill_line}")
    return "\n".join(bullets)
