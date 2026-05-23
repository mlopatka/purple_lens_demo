from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


def read_pdf_structured(path: str | Path, *, include_blocks: bool = True) -> dict[str, Any]:
    """
    Read a PDF and return a JSON-friendly dict: metadata, per-page text, optional blocks, full_text.

    Blocks use PyMuPDF reading order: each entry is bbox (PDF coords, origin top-left) + text.
    Set include_blocks=False to only return plain page text (smaller result).
    """
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    doc = fitz.open(path)
    try:
        pages_out: list[dict[str, Any]] = []
        all_parts: list[str] = []

        for i in range(len(doc)):
            page = doc[i]
            page_num = i + 1
            text = page.get_text().strip()
            all_parts.append(text)

            entry: dict[str, Any] = {
                "number": page_num,
                "text": text,
                "char_count": len(text),
            }

            if include_blocks:
                blocks_raw = page.get_text("blocks")
                blocks: list[dict[str, Any]] = []
                for b in blocks_raw:
                    x0, y0, x1, y1, block_text, _no, block_type = b
                    t = (block_text or "").strip()
                    if not t:
                        continue
                    blocks.append(
                        {
                            "bbox": [float(x0), float(y0), float(x1), float(y1)],
                            "type": int(block_type),
                            "text": t,
                        }
                    )
                entry["blocks"] = blocks
                entry["block_count"] = len(blocks)

            pages_out.append(entry)

        return {
            "path": str(path.resolve()),
            "metadata": {
                "page_count": len(doc),
                "title": doc.metadata.get("title") or None,
                "author": doc.metadata.get("author") or None,
            },
            "pages": pages_out,
            "full_text": "\n\n".join(p for p in all_parts if p).strip(),
        }
    finally:
        doc.close()
