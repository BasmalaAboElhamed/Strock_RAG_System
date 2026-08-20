"""
validation/validators.py

Orchestrator: runs ALL validators in the required sequence.

Validation pipeline (post-generation):
  LLM Output
       |
  SchemaValidator          → fail → Reject
       |
  CitationValidator        → fail → Reject
       |
  ClaimValidator           → fail → Reject (unsupported clinical numbers)
       |
  RecommendationValidator  → fail → Flag (warning, not hard reject)
       |
  SafetyValidator          → fail → Reject
       |
  PASS → Return Answer

A response is ONLY returned as a trusted clinical answer if ALL hard
validators pass.  RecommendationValidator failures are recorded as
warnings rather than hard rejects (because legitimate paraphrasing can
trip the strength check).
"""

from __future__ import annotations

import logging
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple

from validation.schema_validator          import SchemaValidator
from validation.citation_validator        import CitationValidator
from validation.claim_validator           import ClaimValidator
from validation.recommendation_validator  import RecommendationValidator
from validation.safety_validator          import SafetyValidator

logger = logging.getLogger(__name__)


class OutputValidator:
    """
    Runs the full validation pipeline on an LLM response.
    """

    def __init__(self):
        self.schema_val  = SchemaValidator()
        self.cit_val     = CitationValidator()
        self.claim_val   = ClaimValidator()
        self.rec_val     = RecommendationValidator()
        self.safety_val  = SafetyValidator()

    def validate_all(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Run all validators and return (is_valid, validation_report).

        Args:
            response:         The parsed LLM response dict.
            retrieved_chunks: The evidence chunks passed to the LLM.

        Returns:
            Tuple of:
              - is_valid (bool): True only if all hard validators pass
              - validation_report (dict): per-validator results for transparency
        """
        report: Dict[str, Any] = {
            "schema":         {"passed": False, "errors": []},
            "citations":      {"passed": False, "errors": []},
            "claims":         {"passed": False, "errors": []},
            "recommendation": {"passed": False, "warnings": []},
            "safety":         {"passed": False, "errors": []},
            "overall":        False,
        }

        # 1. Schema validation (hard)
        schema_ok, schema_errors = self.schema_val.validate(response)
        report["schema"] = {"passed": schema_ok, "errors": schema_errors}
        if not schema_ok:
            logger.warning("Schema validation FAILED: %s", schema_errors)
            report["overall"] = False
            return False, report

        # 2. Citation validation (hard)
        cit_ok, cit_errors = self.cit_val.validate(response, retrieved_chunks)
        report["citations"] = {"passed": cit_ok, "errors": cit_errors}
        if not cit_ok:
            logger.warning("Citation validation FAILED: %s", cit_errors)
            report["overall"] = False
            return False, report

        # 3. Claim validation (hard for unsupported clinical numbers)
        claim_ok, claim_errors = self.claim_val.validate(response, retrieved_chunks)
        report["claims"] = {"passed": claim_ok, "errors": claim_errors}
        if not claim_ok:
            logger.warning("Claim validation FAILED: %s", claim_errors)
            report["overall"] = False
            return False, report

        # 4. Recommendation strength (soft warning — does not hard-fail)
        rec_ok, rec_warnings = self.rec_val.validate(response, retrieved_chunks)
        report["recommendation"] = {"passed": rec_ok, "warnings": rec_warnings}
        if not rec_ok:
            logger.warning("Recommendation strength WARNING: %s", rec_warnings)
            # Update the response's validation sub-dict to record the warning
            if "validation" in response:
                response["validation"]["recommendation_strength_warning"] = rec_warnings

        # 5. Safety validation (hard)
        safety_ok, safety_errors = self.safety_val.validate(response, retrieved_chunks)
        report["safety"] = {"passed": safety_ok, "errors": safety_errors}
        if not safety_ok:
            logger.warning("Safety validation FAILED: %s", safety_errors)
            report["overall"] = False
            return False, report

        report["overall"] = True
        return True, report
