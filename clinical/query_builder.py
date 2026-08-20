"""
clinical/query_builder.py

Constructs the final query string for retrieval.

Responsibilities:
  1. Medical spelling normalisation (US ↔ UK variants)
  2. Basic query cleaning (strip, collapse whitespace)
  3. Returns a normalised query string ready for embedding + BM25

This is intentionally lightweight — the embedder handles semantic
understanding; spelling normalisation helps BM25 keyword matching.
"""

from __future__ import annotations

import re


# ── US ↔ UK medical spelling map ─────────────────────────────────────────────
# Applied to the query before BM25 tokenisation.
# We normalise TO British spelling (the source guideline uses UK English).
_US_TO_UK: List = [
    (r"\bhemorrhag", "haemorrhag"),
    (r"\banaemia\b", "anaemia"),
    (r"\banemia\b",  "anaemia"),
    (r"\besophag",   "oesophag"),
    (r"\bpediatric", "paediatric"),
    (r"\bdyspnea\b", "dyspnoea"),
    (r"\bedema\b",   "oedema"),
    (r"\bfavorable\b", "favourable"),
    (r"\bischemic",  "ischaemic"),
    (r"\bischemia\b", "ischaemia"),
]

from typing import List


def _normalise_medical_spelling(text: str) -> str:
    for pattern, replacement in _US_TO_UK:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


class QueryBuilder:
    """
    Normalises and prepares a query string for retrieval.
    """

    def build_clinical_query(self, raw_query: str) -> str:
        """
        Clean and normalise a raw user query.

        Args:
            raw_query: The user's original query string.

        Returns:
            A cleaned, spelling-normalised query string.
        """
        if not raw_query:
            return ""

        # Strip leading/trailing whitespace, collapse internal whitespace
        query = " ".join(raw_query.strip().split())

        # Normalise medical spelling for better BM25 keyword matching
        query = _normalise_medical_spelling(query)

        return query
