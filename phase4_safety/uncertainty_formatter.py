"""
phase4_safety/uncertainty_formatter.py

Adapts and enforces evidence-strength-dependent uncertainty language.

Rules (from Day 4 spec):
  - Strong/Direct Evidence:
      Prefix: "The guideline recommends..."
  - Partial/Indirect Evidence:
      Prefix: "The guideline suggests, though this doesn't directly address the full context..."
  - Weak/Conflicting Evidence:
      Prefix: "Limited evidence found; consider consulting the full guideline or specialist..."
  - Below Threshold / Insufficient:
      REFUSE immediately without generation or softening into a speculative guess.
"""

from __future__ import annotations

import re
from typing import Dict, Any


class UncertaintyFormatter:
    """
    Ensures that clinical responses use the precise calibrated uncertainty framing
    corresponding to their verified Evidence Status.
    """

    PREFIX_STRONG = "The guideline recommends"
    PREFIX_MODERATE = "The guideline suggests, though this doesn't directly address"
    PREFIX_LIMITED = "Limited evidence found; consider consulting the full guideline"

    @classmethod
    def apply_uncertainty_framing(cls, clinical_summary: str, evidence_status: str) -> str:
        """
        Ensure the clinical summary begins with or accurately reflects the required uncertainty framing.
        """
        # Defensive coercion: qwen2.5:7b occasionally returns a list; join into string.
        if isinstance(clinical_summary, list):
            clinical_summary = " ".join(str(x) for x in clinical_summary).strip()

        if not clinical_summary or not str(clinical_summary).strip():
            return clinical_summary

        clean_text = str(clinical_summary).strip()


        if evidence_status == "Strong Evidence":
            # Direct recommendation language
            if not re.search(r"\b(?:recommends?|is\s+recommended|guidelines?\s+state)\b", clean_text, re.IGNORECASE):
                return f"{cls.PREFIX_STRONG} that {clean_text[0].lower() + clean_text[1:]}"
            return clean_text

        elif evidence_status == "Moderate Evidence":
            # Conditional / suggestive language
            if not re.search(r"\b(?:suggests?|may\s+be|indicates?)\b", clean_text, re.IGNORECASE):
                return f"{cls.PREFIX_MODERATE} all aspects: {clean_text}"
            return clean_text

        elif evidence_status == "Limited Evidence":
            # Limited evidence caution
            if not re.search(r"\b(?:limited\s+evidence|preliminary|unclear)\b", clean_text, re.IGNORECASE):
                return f"{cls.PREFIX_LIMITED}: {clean_text}"
            return clean_text

        elif evidence_status == "Insufficient Evidence":
            return "Insufficient evidence found in the indexed guidelines to formulate a recommendation. Please consult a clinician directly."

        return clean_text
