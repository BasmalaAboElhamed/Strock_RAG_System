"""
validation/recommendation_validator.py

Validates that the generated response preserves the STRENGTH and CONDITIONALITY
of recommendations from the source evidence.

The system MUST NOT convert conditional recommendations into absolute ones.

Examples of illegal strengthening:
  Source: "may be considered"   → Generated: "is recommended"       ILLEGAL
  Source: "may be given"        → Generated: "must be given"        ILLEGAL
  Source: "conditional"         → Generated: "required"             ILLEGAL
  Source: "consider using"      → Generated: "should always use"    ILLEGAL

Implementation:
  - Detects conditional language in the retrieved evidence
  - Checks if the generated recommendation contains stronger language
    than what the source supports
  - Flags specific patterns of strengthening

This is a conservative validator: it flags potential strengthening but
does not automatically reject, because some paraphrasing is legitimate.
The flag is recorded in the validation result for transparency.
"""

from __future__ import annotations

import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple


# ── Conditional language patterns (as found in medical guidelines) ─────────────
_CONDITIONAL_SOURCE_PATTERNS = [
    r"\bmay\s+be\s+(given|considered|used|administered|appropriate)\b",
    r"\bcan\s+be\s+(given|considered|used|administered)\b",
    r"\bshould\s+be\s+considered\b",
    r"\bconsider\s+(using|giving|administering|starting)\b",
    r"\bif\s+(appropriate|indicated|available|feasible)\b",
    r"\bwhen\s+(appropriate|feasible|indicated)\b",
    r"\bin\s+selected\s+(patients?|cases?)\b",
    r"\bin\s+appropriate\s+(patients?|cases?)\b",
    r"\bat\s+the\s+discretion\s+of\b",
    r"\bconditional(ly)?\b",
    r"\bin\s+some\s+(patients?|cases?)\b",
]

# ── Absolute/strong language patterns (as might appear in generated text) ──────
_ABSOLUTE_GENERATED_PATTERNS = [
    r"\bmust\s+be\s+(given|used|administered|started)\b",
    r"\bis\s+(strongly\s+)?recommended\b",
    r"\bshould\s+(always|be\s+given|be\s+used)\b",
    r"\balways\s+(give|use|administer|start)\b",
    r"\brequired\s+(treatment|therapy|medication)\b",
    r"\bmandatory\b",
]


def _text_has_conditional(text: str) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in _CONDITIONAL_SOURCE_PATTERNS)


def _text_has_absolute(text: str) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in _ABSOLUTE_GENERATED_PATTERNS)


class RecommendationValidator:
    """
    Checks that the generated answer preserves recommendation strength.
    """

    def validate(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, List[str]]:
        """
        Validate recommendation strength preservation.

        Args:
            response:         Parsed LLM response.
            retrieved_chunks: Evidence chunks provided to the LLM.

        Returns:
            (is_valid: bool, warnings: list of warning strings)
        """
        warnings: List[str] = []

        # Skip if refusal
        ev_status = response.get("evidence_status", "")
        if "Insufficient" in ev_status:
            return True, []

        # Check evidence for conditional language
        evidence_text = " ".join(
            c.get("text", "") for c in retrieved_chunks
        )
        has_conditional_in_evidence = _text_has_conditional(evidence_text)

        if not has_conditional_in_evidence:
            # No conditional language in source → no strengthening risk
            return True, []

        # Check generated recommendation for absolute language
        generated_text = " ".join([
            str(response.get("recommendation", "") or ""),
            str(response.get("clinical_summary", "") or ""),
        ])

        if _text_has_absolute(generated_text):
            warnings.append(
                "RECOMMENDATION STRENGTH WARNING: The retrieved evidence uses "
                "conditional language ('may be considered', 'can be given', etc.) "
                "but the generated recommendation uses absolute language ('is "
                "recommended', 'must be', 'should always'). "
                "The generated recommendation may have strengthened a conditional "
                "recommendation beyond what the source evidence supports. "
                "Review the source evidence before clinical use."
            )
            return False, warnings

        return True, []
