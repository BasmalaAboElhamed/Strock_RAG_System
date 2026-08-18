"""
cleaner.py
Step 3 of the implementation plan: Cleaning and normalization.

Rules followed (per plan):
- Remove repeated headers/footers (running titles, page numbers, journal
  running heads) that appear near-identically on many pages.
- Normalize whitespace.
- Preserve section titles, list markers, and clinical terminology exactly.
- Avoid aggressive transformations that could alter medical meaning
  (no stemming, no lowercasing, no removal of numbers/units/percentages).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

from ingestion.pdf_loader import DocumentExtraction

_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")  # de-hyphenate wrapped words


def _normalize_whitespace(text: str) -> str:
    text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _detect_repeated_lines(doc_extraction: DocumentExtraction, min_page_fraction: float = 0.4) -> set:
    """
    Lines that repeat near-identically across a large fraction of pages
    are treated as running headers/footers (e.g. journal name + volume,
    'Integrating stroke services in health-care systems: A practical
    approach', bare page numbers) and stripped.
    """
    line_counts: Counter = Counter()
    total_pages = max(1, len(doc_extraction.pages))

    for page in doc_extraction.pages:
        if not page.raw_text:
            continue
        seen_this_page = set()
        for line in page.raw_text.split("\n"):
            norm = line.strip()
            if not norm or len(norm) > 120:
                continue
            seen_this_page.add(norm)
        for line in seen_this_page:
            line_counts[line] += 1

    threshold = max(3, int(total_pages * min_page_fraction))
    repeated = {line for line, count in line_counts.items() if count >= threshold}
    return repeated


def _is_bare_page_number(line: str) -> bool:
    return bool(re.fullmatch(r"\d{1,4}", line.strip()))


def clean_document(doc_extraction: DocumentExtraction) -> DocumentExtraction:
    """Clean every page's raw_text in place and return the same object."""
    repeated_lines = _detect_repeated_lines(doc_extraction)

    for page in doc_extraction.pages:
        if not page.raw_text:
            continue
        kept_lines: List[str] = []
        for line in page.raw_text.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped in repeated_lines:
                continue
            if _is_bare_page_number(stripped):
                continue
            kept_lines.append(stripped)
        cleaned = "\n".join(kept_lines)
        page.raw_text = _normalize_whitespace(cleaned)

    return doc_extraction
