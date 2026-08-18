"""
pdf_loader.py
Step 2 of the implementation plan: Error-resilient PDF ingestion.

Primary extractor: PyMuPDF (fitz).
Extracts page-level text AND per-block font-size information so that the
chunker (Step 4) can detect section headings structurally instead of
guessing from raw text alone.

Every extraction failure is recorded (not silently dropped) so the
pipeline can fall back to pdfplumber (see pdf_fallback.py) on a
per-page basis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import pymupdf  # PyMuPDF


@dataclass
class TextBlock:
    """A single text block on a page, with layout signal preserved."""
    text: str
    page_number: int          # 1-indexed, matches what a human would cite
    font_size: float
    is_bold: bool
    block_index: int          # order of appearance on the page


@dataclass
class PageExtraction:
    page_number: int
    blocks: List[TextBlock] = field(default_factory=list)
    raw_text: str = ""
    extraction_method: str = "pymupdf"
    error: Optional[str] = None


@dataclass
class DocumentExtraction:
    file_path: str
    pages: List[PageExtraction] = field(default_factory=list)
    failed_pages: List[int] = field(default_factory=list)


def _block_is_bold(span_flags: int) -> bool:
    # PyMuPDF span flag bit 4 (16) = bold, per PyMuPDF span flag docs.
    return bool(span_flags & 2 ** 4)


def extract_with_pymupdf(file_path: str) -> DocumentExtraction:
    """
    Extract every page of a PDF with PyMuPDF, preserving font-size and
    bold information per text block so headings can be detected later.
    Never raises for a single bad page: records the error and moves on,
    so the caller can trigger the pdfplumber fallback for that page only.
    """
    doc_result = DocumentExtraction(file_path=file_path)

    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:  # corrupt / unreadable file
        doc_result.failed_pages = [-1]
        doc_result.pages = [
            PageExtraction(page_number=-1, error=f"document open failed: {exc}")
        ]
        return doc_result

    for page_index in range(len(doc)):
        page_number = page_index + 1
        try:
            page = doc[page_index]
            page_dict = page.get_text("dict")
            blocks: List[TextBlock] = []
            block_idx = 0
            raw_text_parts = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:  # 0 = text block, 1 = image
                    continue
                for line in block.get("lines", []):
                    line_text_parts = []
                    max_font_size = 0.0
                    any_bold = False
                    for span in line.get("spans", []):
                        span_text = span.get("text", "")
                        if not span_text.strip():
                            continue
                        line_text_parts.append(span_text)
                        max_font_size = max(max_font_size, span.get("size", 0.0))
                        any_bold = any_bold or _block_is_bold(span.get("flags", 0))
                    line_text = "".join(line_text_parts).strip()
                    if not line_text:
                        continue
                    blocks.append(
                        TextBlock(
                            text=line_text,
                            page_number=page_number,
                            font_size=round(max_font_size, 1),
                            is_bold=any_bold,
                            block_index=block_idx,
                        )
                    )
                    raw_text_parts.append(line_text)
                    block_idx += 1

            raw_text = "\n".join(raw_text_parts)

            if not raw_text.strip():
                # PyMuPDF returned nothing usable for this page -> flag for fallback
                doc_result.failed_pages.append(page_number)
                doc_result.pages.append(
                    PageExtraction(
                        page_number=page_number,
                        error="empty extraction from pymupdf",
                    )
                )
            else:
                doc_result.pages.append(
                    PageExtraction(
                        page_number=page_number,
                        blocks=blocks,
                        raw_text=raw_text,
                        extraction_method="pymupdf",
                    )
                )

        except Exception as exc:
            doc_result.failed_pages.append(page_number)
            doc_result.pages.append(
                PageExtraction(page_number=page_number, error=f"pymupdf error: {exc}")
            )

    doc.close()
    return doc_result
