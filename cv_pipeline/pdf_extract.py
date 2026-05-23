from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF


def load_cv_text(path: str | Path) -> str:
    """Load plain text from a `.pdf` or `.txt` file."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported file type: {path.suffix} (use .pdf or .txt)")
    doc = fitz.open(path)
    try:
        parts: list[str] = []
        for page in doc:
            parts.append(page.get_text())
    finally:
        doc.close()
    return "\n".join(parts).strip()
