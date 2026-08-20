"""
pdf_fallback.py
Step 2 (continued): pdfplumber fallback extractor.

Used only for pages that PyMuPDF could not extract reliably
(see pdf_loader.PageExtraction.error). Also used to pull tables
out of every page, since PyMuPDF has no table model and the plan
requires tables to be preserved where possible (Step 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pdfplumber

from ingestion.pdf_loader import DocumentExtraction, PageExtraction


@dataclass
class TableExtraction:
    page_number: int
    table_index: int
    rows: List[List[Optional[str]]] = field(default_factory=list)

    def to_markdown(self) -> str:
        if not self.rows:
            return ""
        header, *body = self.rows
        header_line = "| " + " | ".join((c or "").strip() for c in header) + " |"
        sep_line = "| " + " | ".join("---" for _ in header) + " |"
        body_lines = [
            "| " + " | ".join((c or "").strip() for c in row) + " |" for row in body
        ]
        return "\n".join([header_line, sep_line, *body_lines])


def recover_failed_pages(doc_extraction: DocumentExtraction) -> DocumentExtraction:
    """Re-extract every page flagged as failed using pdfplumber, in place."""
    if not doc_extraction.failed_pages:
        return doc_extraction

    with pdfplumber.open(doc_extraction.file_path) as pdf:
        for i, page in enumerate(doc_extraction.pages):
            if page.page_number not in doc_extraction.failed_pages:
                continue
            if page.page_number < 1 or page.page_number > len(pdf.pages):
                continue
            try:
                plumber_page = pdf.pages[page.page_number - 1]
                text = plumber_page.extract_text() or ""
                if text.strip():
                    doc_extraction.pages[i] = PageExtraction(
                        page_number=page.page_number,
                        raw_text=text,
                        extraction_method="pdfplumber_fallback",
                    )
                else:
                    doc_extraction.pages[i].error = (
                        (doc_extraction.pages[i].error or "")
                        + " | pdfplumber also returned empty text"
                    )
            except Exception as exc:
                doc_extraction.pages[i].error = (
                    (doc_extraction.pages[i].error or "") + f" | pdfplumber failed: {exc}"
                )
    return doc_extraction


def extract_tables(file_path: str) -> List[TableExtraction]:
    """Extract every table in the document via pdfplumber, tagged by page."""
    tables: List[TableExtraction] = []
    with pdfplumber.open(file_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            page_number = page_index + 1
            try:
                found = page.extract_tables()
            except Exception:
                found = []
            for t_idx, raw_table in enumerate(found):
                if not raw_table or len(raw_table) < 2:
                    continue  # skip noise: need at least a header + one row
                tables.append(
                    TableExtraction(page_number=page_number, table_index=t_idx, rows=raw_table)
                )
    return tables
