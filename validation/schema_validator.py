"""
validation/schema_validator.py

Validates the structure of the LLM's JSON output against the canonical
Phase 3 response schema.

The schema requires:
  - clinical_summary: str or None
  - recommendation: str or None  
  - evidence_status: one of the four allowed values
  - supporting_evidence: list of evidence dicts
  - citations: list of citation dicts
  - safety_status: str
  - validation: dict with required sub-fields

A response that fails schema validation is REJECTED — it is never returned
as a trusted clinical answer.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple

from config import (
    EVIDENCE_STATUS_STRONG,
    EVIDENCE_STATUS_MODERATE,
    EVIDENCE_STATUS_LIMITED,
    EVIDENCE_STATUS_INSUFFICIENT,
)

VALID_EVIDENCE_STATUSES = {
    EVIDENCE_STATUS_STRONG,
    EVIDENCE_STATUS_MODERATE,
    EVIDENCE_STATUS_LIMITED,
    EVIDENCE_STATUS_INSUFFICIENT,
}

# Required keys for the top-level response
_TOP_LEVEL_KEYS = [
    "clinical_summary",
    "recommendation",
    "evidence_status",
    "supporting_evidence",
    "citations",
    "safety_status",
    "validation",
]

# Required keys for each supporting_evidence item
_EVIDENCE_ITEM_KEYS = ["text", "document", "section", "page", "chunk_id"]

# Required keys for each citation
_CITATION_KEYS = ["document", "section", "page", "chunk_id"]

# Required keys for the validation sub-dict
_VALIDATION_KEYS = [
    "schema_valid",
    "citations_valid",
    "claims_supported",
    "hallucination_check",
]


class SchemaValidator:
    """Validates the LLM response against the canonical output schema."""

    def validate(self, response: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate a response dict.

        Returns:
            (is_valid: bool, errors: list of error strings)
        """
        errors: List[str] = []

        if not isinstance(response, dict):
            return False, ["Response is not a dict."]

        # 1. Top-level key presence
        for key in _TOP_LEVEL_KEYS:
            if key not in response:
                errors.append(f"Missing top-level key: '{key}'")

        if errors:  # can't continue checking if top-level missing
            return False, errors

        # 2. Evidence status value
        ev_status = response.get("evidence_status", "")
        if ev_status not in VALID_EVIDENCE_STATUSES:
            errors.append(
                f"Invalid evidence_status '{ev_status}'. "
                f"Must be one of: {sorted(VALID_EVIDENCE_STATUSES)}"
            )

        # 3. supporting_evidence structure
        se = response.get("supporting_evidence", [])
        if not isinstance(se, list):
            errors.append("'supporting_evidence' must be a list.")
        else:
            for i, item in enumerate(se):
                if not isinstance(item, dict):
                    errors.append(f"supporting_evidence[{i}] is not a dict.")
                    continue
                for key in _EVIDENCE_ITEM_KEYS:
                    if key not in item:
                        errors.append(f"supporting_evidence[{i}] missing key '{key}'")
                # Page must be an integer
                if "page" in item and not isinstance(item["page"], int):
                    errors.append(f"supporting_evidence[{i}].page must be int")
                # text must be non-empty
                if "text" in item and not str(item.get("text", "")).strip():
                    errors.append(f"supporting_evidence[{i}].text is empty")

        # 4. citations structure
        cits = response.get("citations", [])
        if not isinstance(cits, list):
            errors.append("'citations' must be a list.")
        else:
            for i, cit in enumerate(cits):
                if not isinstance(cit, dict):
                    errors.append(f"citations[{i}] is not a dict.")
                    continue
                for key in _CITATION_KEYS:
                    if key not in cit:
                        errors.append(f"citations[{i}] missing key '{key}'")
                if "page" in cit and not isinstance(cit["page"], int):
                    errors.append(f"citations[{i}].page must be int")
                if "document" in cit and not str(cit.get("document", "")).strip():
                    errors.append(f"citations[{i}].document is empty")

        # 5. validation sub-dict
        val = response.get("validation", {})
        if not isinstance(val, dict):
            errors.append("'validation' must be a dict.")
        else:
            for key in _VALIDATION_KEYS:
                if key not in val:
                    errors.append(f"validation sub-dict missing key '{key}'")

        # 6. If not a refusal, clinical content and citations must be present
        is_refusal = EVIDENCE_STATUS_INSUFFICIENT in str(ev_status)
        if not is_refusal:
            if not response.get("clinical_summary") and not response.get("recommendation"):
                errors.append("Non-refusal response has neither clinical_summary nor recommendation")
            if not se:
                errors.append("Non-refusal response has no supporting_evidence")
            if not cits:
                errors.append("Non-refusal response has no citations")

        return len(errors) == 0, errors
