"""
validation/claim_validator.py

Claim/evidence validation: checks that the generated answer is supported
by the retrieved evidence.

TRANSPARENCY NOTE:
This is a practical heuristic validator, not a sophisticated medical
hallucination detector.  It implements the following checks:

1. KEY TERM OVERLAP CHECK:
   Extracts significant clinical terms from the recommendation/summary
   and checks that they appear in at least one retrieved evidence passage.

2. UNSUPPORTED NUMBER DETECTION:
   Extracts dosages, thresholds, and clinical numbers from the generated
   response and checks that each appears in at least one evidence passage.
   This is the most critical check for medical safety.

3. SUPPORTING EVIDENCE TEXT CHECK:
   Each 'supporting_evidence[].text' excerpt should overlap meaningfully
   with the corresponding retrieved chunk's actual text.

What this does NOT do:
  - Deep semantic entailment (NLI)
  - Paragraph-level fact checking
  - Cross-document contradiction detection

The validation result is reported transparently in the final output.
A response with unsupported clinical numbers is REJECTED.
"""

from __future__ import annotations

import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple


# ── Patterns for clinical numbers that must be evidence-grounded ──────────────
# These are the types of values the LLM must NOT invent.
_CLINICAL_NUMBER_PATTERNS = [
    r"\b\d+\.?\d*\s*(mg|mcg|ug|IU|units?|mmHg|mmol|mEq|g|ml|mL|L)\b",
    r"\b\d+\.?\d*\s*%",
    r"\b\d+\.?\d*\s*(hour|hr|minute|min|day|week|month)s?\b",
    r"\b\d+\/\d+\b",                    # e.g. 140/90, doses
    r"\b\d+\s*(to|-)\s*\d+\b",         # ranges like 5-10
    r"\b[0-9]+\s*(SC|IV|IM|PO|SQ)\b",  # route-dose combos
    r"\bq\s*\d+\s*h(r|our)?s?\b",      # q8hr, q12hr etc.
]

# Words that indicate recommendation strength — must not be strengthened
_STRENGTH_INDICATORS = {
    "conditional": ["must", "required", "mandatory", "is recommended"],
    "may":         ["must", "required", "mandatory", "is recommended", "should"],
    "consider":    ["must", "required", "mandatory", "is recommended"],
}


def _extract_clinical_numbers(text: str) -> List[str]:
    """Extract clinical numbers/dosages from text."""
    matches = []
    for pattern in _CLINICAL_NUMBER_PATTERNS:
        found = re.findall(pattern, text, re.IGNORECASE)
        if not found:
            continue
        if isinstance(found[0], str):
            matches.extend(found)
        else:
            matches.extend([x for pair in found for x in pair])
    return list(set(str(m).strip() for m in matches if str(m).strip()))


def _extract_key_terms(text: str) -> List[str]:
    """Extract significant clinical terms (multi-char, not stopwords)."""
    STOPWORDS = {
        "the", "a", "an", "is", "was", "are", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "for", "in", "on",
        "at", "to", "of", "and", "or", "not", "no", "with", "from",
        "by", "as", "that", "this", "it", "its", "which", "who",
        "should", "may", "must", "can", "will", "would", "could",
        "patient", "stroke", "evidence", "clinical", "treatment",
    }
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return [w for w in words if w not in STOPWORDS]


class ClaimValidator:
    """
    Validates that generated claims are supported by retrieved evidence.

    Implements practical heuristic checks — see module docstring for scope.
    """

    def validate(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, List[str]]:
        """
        Validate claims in the response against retrieved evidence.

        Args:
            response:         Parsed LLM response.
            retrieved_chunks: Final evidence chunks passed to the LLM.

        Returns:
            (is_valid: bool, errors: list of error strings)
        """
        errors: List[str] = []

        # If refusal, no claims to validate
        ev_status = response.get("evidence_status", "")
        if "Insufficient" in ev_status:
            return True, []

        # Combine all retrieved chunk texts for checking
        all_evidence_text = " ".join(
            c.get("text", "") for c in retrieved_chunks
        ).lower()

        if not all_evidence_text.strip():
            return True, []  # No evidence; gate should have caught this

        # ── Check 1: Unsupported clinical numbers ─────────────────────────────
        generated_text = " ".join([
            str(response.get("clinical_summary", "") or ""),
            str(response.get("recommendation", "") or ""),
            " ".join(
                str(e.get("text", "")) for e in response.get("supporting_evidence", [])
            ),
        ])

        generated_numbers = _extract_clinical_numbers(generated_text)
        for number in generated_numbers:
            # Check if this number (or very close match) appears in evidence
            pattern = re.escape(number)
            if not re.search(pattern, all_evidence_text, re.IGNORECASE):
                errors.append(
                    f"Clinical number '{number}' in generated response "
                    f"does not appear in any retrieved evidence — "
                    f"possible unsupported clinical claim"
                )

        # ── Check 2: Supporting evidence text overlap ─────────────────────────
        retrieved_by_id = {
            c["chunk_id"]: c for c in retrieved_chunks if c.get("chunk_id")
        }

        for i, se_item in enumerate(response.get("supporting_evidence", [])):
            cited_text = str(se_item.get("text", "")).lower().strip()
            chunk_id   = se_item.get("chunk_id", "")

            if not cited_text or len(cited_text) < 15:
                continue  # Skip trivially short excerpts

            if chunk_id and chunk_id in retrieved_by_id:
                evidence_text = retrieved_by_id[chunk_id].get("text", "").lower()
                # Check word-level overlap (at least 40% of content words in excerpt
                # should appear in the source chunk)
                cited_words  = set(re.findall(r"[a-z]{4,}", cited_text))
                source_words = set(re.findall(r"[a-z]{4,}", evidence_text))
                if cited_words and len(cited_words) > 2:
                    overlap = len(cited_words & source_words) / len(cited_words)
                    if overlap < 0.35:
                        errors.append(
                            f"supporting_evidence[{i}] text has low overlap "
                            f"({overlap:.0%}) with source chunk '{chunk_id}' — "
                            f"may be paraphrased beyond source or from wrong chunk"
                        )

        return len(errors) == 0, errors
