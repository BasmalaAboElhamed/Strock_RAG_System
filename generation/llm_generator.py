"""
generation/llm_generator.py

LLM generation using Ollama qwen2.5:7b.

Responsibilities:
  1. Apply the grounding system prompt on every call
  2. Build the user prompt from query + retrieved evidence
  3. Call Ollama via the ollama Python library
  4. Parse the JSON response
  5. Return the structured output dict OR a refusal dict

The LLM is NEVER called if:
  - No evidence was retrieved
  - Evidence sufficiency gate rejected the evidence (handled in pipeline.py)
  - RiskScopeClassifier flagged the query

If the LLM returns malformed JSON, the generator returns a refusal dict
rather than propagating a crash.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Optional

from config import (
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_REQUEST_TIMEOUT,
    OLLAMA_BASE_URL,
    EVIDENCE_STATUS_STRONG,
    EVIDENCE_STATUS_MODERATE,
    EVIDENCE_STATUS_LIMITED,
    EVIDENCE_STATUS_INSUFFICIENT,
)
from generation.system_prompt import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


# ── Refusal response factory ──────────────────────────────────────────────────

def make_refusal_response(reason: str = "Insufficient Evidence") -> Dict[str, Any]:
    """
    Returns the standard refusal JSON structure.

    Used when:
      - Evidence gate fails before LLM call
      - LLM is called but returns insufficient/bad output
      - Safety classifier blocks the query
    """
    return {
        "clinical_summary": None,
        "recommendation": None,
        "evidence_status": EVIDENCE_STATUS_INSUFFICIENT,
        "supporting_evidence": [],
        "citations": [],
        "safety_status": f"Refused: {reason}",
        "validation": {
            "schema_valid": True,
            "citations_valid": True,
            "claims_supported": False,
            "hallucination_check": "refused",
        },
    }


# ── JSON extraction from LLM output ──────────────────────────────────────────

def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    """
    Extract a JSON object from the LLM's raw text output.

    The model is prompted to return ONLY JSON, but it may occasionally wrap
    output in markdown code fences.  This function handles that defensively.
    """
    if not raw:
        return None

    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw.strip())
    raw = raw.strip()

    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try to find the first { ... } block
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ── Main generator class ───────────────────────────────────────────────────────

class QwenGenerator:
    """
    Generates evidence-grounded clinical responses using Ollama qwen2.5:7b.

    The grounding system prompt is applied on EVERY call.
    The LLM is instructed to return structured JSON only.
    """

    def __init__(
        self,
        model: str = LLM_MODEL_NAME,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
        timeout: int = LLM_REQUEST_TIMEOUT,
        base_url: str = OLLAMA_BASE_URL,
    ):
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.timeout     = timeout
        self.base_url    = base_url
        self._client     = None

    def _get_client(self):
        """Lazy-init the Ollama client."""
        if self._client is None:
            import ollama
            self._client = ollama.Client(host=self.base_url, timeout=self.timeout)
        return self._client

    def generate(
        self,
        query: str,
        evidence_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate a grounded clinical answer.

        Args:
            query:           The normalised clinical query.
            evidence_chunks: Final retrieved EvidenceChunk dicts (post-reranking).

        Returns:
            Structured response dict, or a refusal dict on failure.
        """
        if not evidence_chunks:
            logger.warning("generate() called with empty evidence_chunks — returning refusal.")
            return make_refusal_response("Insufficient Evidence")

        user_prompt = build_user_prompt(query, evidence_chunks)

        try:
            client = self._get_client()
            response = client.chat(
                model=self.model,
                messages=[
                    {"role": "system",  "content": SYSTEM_PROMPT},
                    {"role": "user",    "content": user_prompt},
                ],
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            )

            raw_content = response["message"]["content"]
            logger.debug("Raw LLM output: %s", raw_content[:500])

        except Exception as e:
            logger.error("Ollama generation failed: %s", e)
            return make_refusal_response(f"LLM error: {str(e)[:100]}")

        # Parse the JSON response
        parsed = _extract_json(raw_content)
        if parsed is None:
            logger.warning("LLM returned non-parseable output: %s", raw_content[:300])
            return make_refusal_response("LLM returned non-JSON output")

        # Ensure required top-level keys exist (defensive defaults)
        parsed.setdefault("clinical_summary", None)
        parsed.setdefault("recommendation", None)
        parsed.setdefault("evidence_status", EVIDENCE_STATUS_INSUFFICIENT)
        parsed.setdefault("supporting_evidence", [])
        parsed.setdefault("citations", [])
        parsed.setdefault("safety_status", "Supported")
        if not isinstance(parsed.get("validation"), dict):
            parsed["validation"] = {}
        parsed["validation"].setdefault("schema_valid", True)
        parsed["validation"].setdefault("citations_valid", True)
        parsed["validation"].setdefault("claims_supported", True)
        parsed["validation"].setdefault("hallucination_check", "passed")

        # Coerce list fields to str if LLM returns a list
        for field in ("clinical_summary", "recommendation"):
            val = parsed.get(field)
            if isinstance(val, list):
                parsed[field] = " ".join(str(item) for item in val).strip() or None
            elif val is not None:
                parsed[field] = str(val).strip() or None

        # Normalise evidence_status if LLM outputs non-schema variation
        _VALID_STATUSES = {
            EVIDENCE_STATUS_STRONG,
            EVIDENCE_STATUS_MODERATE,
            EVIDENCE_STATUS_LIMITED,
            EVIDENCE_STATUS_INSUFFICIENT,
        }
        _STATUS_REMAP = {
            "sufficient evidence":   EVIDENCE_STATUS_MODERATE,
            "adequate evidence":     EVIDENCE_STATUS_MODERATE,
            "partial evidence":      EVIDENCE_STATUS_LIMITED,
            "weak evidence":         EVIDENCE_STATUS_LIMITED,
            "no evidence":           EVIDENCE_STATUS_INSUFFICIENT,
        }
        ev = str(parsed.get("evidence_status", "")).strip()
        if ev not in _VALID_STATUSES:
            parsed["evidence_status"] = _STATUS_REMAP.get(
                ev.lower(), EVIDENCE_STATUS_INSUFFICIENT
            )

        # If recommendation is present but clinical_summary is null, populate from recommendation
        if parsed.get("recommendation") and not parsed.get("clinical_summary"):
            parsed["clinical_summary"] = str(parsed["recommendation"]).strip()
        elif parsed.get("clinical_summary") and not parsed.get("recommendation"):
            parsed["recommendation"] = str(parsed["clinical_summary"]).strip()

        return parsed

    def _fallback_response(self) -> Dict[str, Any]:
        """Alias for make_refusal_response — used by pipeline.py."""
        return make_refusal_response("Insufficient Evidence")
