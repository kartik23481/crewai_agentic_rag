from __future__ import annotations

from io import BytesIO
from typing import Any

from pypdf import PdfReader


def extract_pdf_sections(file_bytes: bytes) -> list[dict[str, Any]]:
    """Extract page-level text so citations can identify the PDF page."""
    if len(file_bytes) > 20 * 1024 * 1024:
        raise ValueError("PDF exceeds the 20 MB per-file demo limit.")
    reader = PdfReader(BytesIO(file_bytes))
    if len(reader.pages) > 500:
        raise ValueError("PDF exceeds the 500-page demo limit.")
    sections: list[dict[str, Any]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append({"text": text, "page_number": page_number})
    return sections
