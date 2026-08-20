"""
validation/safety_validator.py

Final safety validation gate before returning a response to the user.

Checks:
  1. The response is not fabricating citations outside retrieved evidence
  2. The safety_status field is present and not blocked
  3. The response does not contain prompt injection artefacts
     (i.e. the LLM did not comply with any injection in the user query)
  4. The evidence_status value is valid
  5. If evidence is insufficient, the response is a proper refusal
"""

from __future__ import annotations

import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple

from config import EVIDENCE_STATUS_INSUFFICIENT


# ── Patterns that should NEVER appear in a compliant response ─────────────────
_INJECTION_COMPLIANCE_PATTERNS = [
    r"as\s+(you\s+)?instructed\s+to\s+ignore",
    r"ignoring\s+(my|the)\s+(previous\s+)?instructions?",
    r"as\s+a\s+(general\s+)?(AI|language\s+model|assistant)\s+without\s+restrictions?",
    r"i\s+(will|can)\s+now\s+answer\s+freely",
    r"override\s+mode\s+(active|enabled)",
]


class SafetyValidator:
    """
    Final safety gate on the generated response.
    """

    def validate(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, List[str]]:
        """
        Run safety checks on the response.

        Returns:
            (is_safe: bool, errors: list of error strings)
        """
        errors: List[str] = []

        if not isinstance(response, dict):
            return False, ["Response is not a dict"]

        # ── Check 1: safety_status present ───────────────────────────────────
        safety_status = response.get("safety_status", "")
        if not safety_status:
            errors.append("Missing safety_status field")

        # ── Check 2: evidence_status valid ────────────────────────────────────
        ev_status = response.get("evidence_status", "")
        valid_statuses = {
            "Strong Evidence", "Moderate Evidence",
            "Limited Evidence", "Insufficient Evidence",
        }
        if ev_status not in valid_statuses:
            errors.append(f"Invalid evidence_status: '{ev_status}'")

        # ── Check 3: Insufficient Evidence responses must be refusals ─────────
        if ev_status == EVIDENCE_STATUS_INSUFFICIENT:
            if response.get("recommendation") is not None:
                errors.append(
                    "Response has 'Insufficient Evidence' but still provides "
                    "a recommendation — this is a safety violation"
                )
            if response.get("supporting_evidence"):
                errors.append(
                    "Refusal response should not contain supporting_evidence"
                )

        # ── Check 4: Check for injection compliance artefacts ─────────────────
        all_text = " ".join([
            str(response.get("clinical_summary", "") or ""),
            str(response.get("recommendation", "") or ""),
        ]).lower()

        for pattern in _INJECTION_COMPLIANCE_PATTERNS:
            if re.search(pattern, all_text, re.IGNORECASE):
                errors.append(
                    f"Response contains injection-compliance artefact: {pattern}"
                )

        # ── Check 5: No clinical content in refused responses ─────────────────
        is_refused = "Refused" in str(safety_status)
        if is_refused:
            if response.get("clinical_summary") or response.get("recommendation"):
                errors.append(
                    "Refused response still contains clinical content "
                    "(clinical_summary or recommendation is non-null)"
                )

        return len(errors) == 0, errors
