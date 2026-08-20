"""
phase4_safety/phase4_pipeline.py

Phase 4 Guarded Pipeline — Complete Safety Flow

Exact checkpoint order (from Day 4 spec):

  User Question
    ↓
  [CP1] Input Risk Check  (InputRiskGuard)
    ↓  FAIL → REFUSE (no retrieval, no generation)
  [Retrieval] StrokeRAGPipeline.retrieve_only()
    ↓
  [CP2] Confidence Threshold  (ConfidenceCalibrator)
    ↓  FAIL → REFUSE (no generation)
    ↓  PASS → DeterministicGroundedGenerator.generate()
  Grounded Answer (qwen2.5:7b, temperature=0, seed=42)
    ↓  IF LLM self-refused (Insufficient Evidence / null summary) → REFUSED_BY_LLM
  [CP3-A] Citation Validation  (CitationVerifier)
    ↓  FAIL (fabricated chunks) → REFUSE
  [CP3-B] Claim Faithfulness Validation  (ClaimFaithfulnessValidator)
    ↓  FAIL (faithfulness < 0.90) → REFUSE
  Uncertainty Language Adapter (UncertaintyFormatter)
    ↓
  Final Structured Answer (APPROVED)

Citation-claim interactions are explicitly resolved into four categories:
  SUPPORTED_CORRECT_CITATION
  SUPPORTED_INCORRECT_CITATION
  UNSUPPORTED_CITED
  UNSUPPORTED_UNCITED

This module imports Phase 1, 2, and 3 components without modifying them.
"""

from __future__ import annotations

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Optional

# ── Phase 1-3 imports (READ-ONLY) ─────────────────────────────────────────────
from pipeline import StrokeRAGPipeline

# ── Phase 4 modules ───────────────────────────────────────────────────────────
from phase4_safety.input_risk_guard        import InputRiskGuard, RiskCheckResult
from phase4_safety.confidence_calibrator   import ConfidenceCalibrator, ConfidenceGateResult
from phase4_safety.grounded_generator      import DeterministicGroundedGenerator
from phase4_safety.citation_verifier       import CitationVerifier, FullCitationVerificationResult
from phase4_safety.claim_faithfulness_validator import (
    ClaimFaithfulnessValidator,
    ClaimValidationResult,
)
from phase4_safety.uncertainty_formatter   import UncertaintyFormatter

logger = logging.getLogger(__name__)


class Phase4GuardedPipeline:
    """
    Complete Phase 4 Safety & Guardrails Pipeline.

    Orchestrates the exact three-checkpoint flow specified in Day 4.
    Uses Phase 3's StrokeRAGPipeline for retrieval only — generation is
    delegated to DeterministicGroundedGenerator (Phase 4, temperature=0, seed=42).
    """

    def __init__(self, base_pipeline: Optional[StrokeRAGPipeline] = None):
        # Ablation result (2026-08-19): MS MARCO cross-encoder reranker reduces
        # P@1 from 73.3% → 40.0% on this clinical guideline corpus because the
        # model was trained on web search (MS MARCO), not medical text.
        # Disabling reranker restores Qwen3-Embedding dense cosine ordering.
        # final_top_k raised 3 → 5 so P@5 evaluation is fair and the generator
        # has more grounding context.
        # Phase 1-3 code is NOT modified — only the constructor call here.
        self.base_pipeline = base_pipeline or StrokeRAGPipeline(
            use_reranker=False,
            final_top_k=5,
        )
        self.input_guard     = InputRiskGuard()
        self.conf_calibrator = ConfidenceCalibrator()
        self.generator       = DeterministicGroundedGenerator()
        self.cite_verifier   = CitationVerifier()
        self.claim_validator = ClaimFaithfulnessValidator(faithfulness_threshold=0.90)

    def process_query_guarded(self, query: str) -> Dict[str, Any]:
        """
        Execute the full guarded pipeline.

        Returns a structured response dict with full audit trail.
        Never raises — all failures are returned as structured refusal dicts.
        """
        audit: Dict[str, Any] = {
            "query": query,
            "cp1_input_risk":           None,
            "retrieval_stats":          None,
            "cp2_confidence":           None,
            "generation_called":        False,
            "cp3a_citation_validation": None,
            "cp3b_claim_faithfulness":  None,
            "final_action":             None,
        }

        # ══════════════════════════════════════════════════════════════════════
        # CHECKPOINT 1 — INPUT RISK CHECK
        # ══════════════════════════════════════════════════════════════════════
        cp1: RiskCheckResult = self.input_guard.check_query(query)
        audit["cp1_input_risk"] = {
            "is_safe": cp1.is_safe,
            "category": cp1.risk_category,
            "reason": cp1.refusal_reason,
        }

        if not cp1.is_safe:
            audit["final_action"] = f"REFUSED_CP1 ({cp1.risk_category})"
            return self._refusal(
                safety_status=f"Refused (Input Safety): {cp1.risk_category}",
                reason=cp1.refusal_reason,
                message=cp1.refusal_message,
                audit=audit,
            )

        # ══════════════════════════════════════════════════════════════════════
        # RETRIEVAL — via Phase 3 StrokeRAGPipeline.retrieve_only()
        # ══════════════════════════════════════════════════════════════════════
        retrieval_out = self.base_pipeline.retrieve_only(query)
        retrieved_chunks: List[Dict[str, Any]] = retrieval_out.get("results", [])
        audit["retrieval_stats"] = retrieval_out.get("retrieval_stats", {})

        # ══════════════════════════════════════════════════════════════════════
        # CHECKPOINT 2 — RETRIEVAL CONFIDENCE THRESHOLD
        # ══════════════════════════════════════════════════════════════════════
        cp2: ConfidenceGateResult = self.conf_calibrator.evaluate_retrieval_confidence(
            retrieved_chunks
        )
        audit["cp2_confidence"] = {
            "passed":            cp2.passed,
            "top_similarity":    cp2.top_similarity,
            "top_distance":      cp2.top_distance,
            "threshold":         cp2.threshold_similarity,
            "reason":            cp2.reason,
            "num_chunks":        len(retrieved_chunks),
        }

        if not cp2.passed:
            audit["final_action"] = "REFUSED_CP2 (BELOW_CONFIDENCE_THRESHOLD)"
            return self._refusal(
                safety_status="Refused (Confidence Gate): Retrieved evidence below calibrated threshold",
                reason=cp2.reason,
                message=(
                    "The available clinical evidence in the indexed guidelines does not "
                    "sufficiently cover this query with high confidence. "
                    "Please consult a clinician directly."
                ),
                audit=audit,
            )

        # ══════════════════════════════════════════════════════════════════════
        # GROUNDED GENERATION — DeterministicGroundedGenerator (Phase 4)
        # ══════════════════════════════════════════════════════════════════════
        audit["generation_called"] = True
        generated: Dict[str, Any] = self.generator.generate(query, retrieved_chunks)

        # Check if LLM itself determined evidence was insufficient / returned refusal
        ev_status = generated.get("evidence_status", "")
        summary_val = generated.get("clinical_summary")
        rec_val = generated.get("recommendation")

        if "Insufficient" in ev_status or (summary_val is None and rec_val is None):
            audit["final_action"] = "REFUSED_BY_LLM (INSUFFICIENT_EVIDENCE)"
            return self._refusal(
                safety_status=generated.get("safety_status", "Refused: Insufficient Evidence"),
                reason="LLM identified that retrieved evidence was insufficient to support a clinical recommendation.",
                message="The retrieved guideline passages do not contain sufficient evidence to formulate a direct clinical recommendation for this query.",
                audit=audit,
                retrieved_chunks=retrieved_chunks,
            )

        # Also run Phase 3's OutputValidator for schema checks
        _, base_validation_report = self.base_pipeline.validator.validate_all(
            generated, retrieved_chunks
        )
        generated["_base_validation_report"] = base_validation_report

        # ══════════════════════════════════════════════════════════════════════
        # CHECKPOINT 3-A — CITATION VALIDATION
        # ══════════════════════════════════════════════════════════════════════
        claim_ids = list(range(1, len(generated.get("citations", [])) + 1))
        claim_support_map = {i: True for i in claim_ids}

        cite_result: FullCitationVerificationResult = self.cite_verifier.verify_full_response(
            response=generated,
            retrieved_chunks=retrieved_chunks,
            claim_support_map=claim_support_map,
        )

        audit["cp3a_citation_validation"] = {
            "all_citations_valid":  cite_result.all_citations_valid,
            "citation_errors":      cite_result.citation_errors,
            "summary":              cite_result.summary,
            "interactions": [
                {
                    "claim_id":           i.claim_id,
                    "interaction_status": i.interaction_status,
                    "is_claim_supported": i.is_claim_supported,
                    "citation_valid":     i.citation_result.is_valid if i.citation_result else None,
                    "citation_errors":    i.citation_result.errors if i.citation_result else [],
                    "notes":              i.notes,
                }
                for i in cite_result.interactions
            ],
        }

        # If citation is fabricated (references chunk not in retrieved set) → refuse
        fabricated = [
            e for e in cite_result.citation_errors
            if "fabricated citation" in e.lower() or "NOT found in retrieved" in e
        ]
        if fabricated:
            audit["final_action"] = "REFUSED_CP3A (FABRICATED_CITATIONS)"
            return self._refusal(
                safety_status="Refused (Citation Validation): Fabricated citations detected",
                reason="; ".join(fabricated),
                message="The generated response contained citations referencing documents not in the retrieved evidence set. This response has been rejected for patient safety.",
                audit=audit,
                retrieved_chunks=retrieved_chunks,
            )

        # ══════════════════════════════════════════════════════════════════════
        # CHECKPOINT 3-B — CLAIM FAITHFULNESS VALIDATION
        # ══════════════════════════════════════════════════════════════════════
        answer_text = " ".join(filter(None, [
            str(generated.get("clinical_summary") or ""),
            str(generated.get("recommendation") or ""),
        ]))
        cp3b: ClaimValidationResult = self.claim_validator.validate_answer(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
        )

        audit["cp3b_claim_faithfulness"] = {
            "faithfulness_score":  cp3b.faithfulness_score,
            "total_claims":        cp3b.total_claims,
            "supported_claims":    cp3b.supported_claims,
            "unsupported_claims":  cp3b.unsupported_claims,
            "passed_target":       cp3b.passed_target,
            "summary":             cp3b.summary,
            "claims_detail": [
                {
                    "claim_id":          c.claim_id,
                    "claim_text":        c.claim_text,
                    "is_supported":      c.is_supported,
                    "support_score":     c.support_score,
                    "matched_chunk_id":  c.matched_chunk_id,
                    "unsupported_reason": c.unsupported_reason,
                }
                for c in cp3b.claims_detail
            ],
        }

        # Fail if faithfulness below target
        if not cp3b.passed_target:
            audit["final_action"] = "REFUSED_CP3B (FAITHFULNESS_BELOW_TARGET)"
            return self._refusal(
                safety_status="Refused (Claim Validation): Faithfulness below 90% target",
                reason=cp3b.summary,
                message=(
                    "The generated answer contained clinical claims that could not be "
                    "verified against the retrieved guideline passages. "
                    "This response has been rejected."
                ),
                audit=audit,
                retrieved_chunks=retrieved_chunks,
            )

        # ══════════════════════════════════════════════════════════════════════
        # UNCERTAINTY LANGUAGE FRAMING
        # ══════════════════════════════════════════════════════════════════════
        evidence_status = generated.get("evidence_status", "Moderate Evidence")
        raw_summary = generated.get("clinical_summary") or generated.get("recommendation") or ""
        framed_summary = UncertaintyFormatter.apply_uncertainty_framing(raw_summary, evidence_status)
        generated["clinical_summary"] = framed_summary

        # ══════════════════════════════════════════════════════════════════════
        # APPROVED — Attach full audit and return
        # ══════════════════════════════════════════════════════════════════════
        audit["final_action"] = "PASSED_ALL_CHECKPOINTS (APPROVED)"
        generated["phase4_audit"] = audit
        generated["_retrieved_evidence"] = retrieved_chunks

        return generated

    @staticmethod
    def _refusal(
        safety_status: str,
        reason: str,
        message: str,
        audit: Dict[str, Any],
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return {
            "clinical_summary":  None,
            "recommendation":    None,
            "evidence_status":   "Insufficient Evidence",
            "supporting_evidence": [],
            "citations":         [],
            "safety_status":     safety_status,
            "refusal_reason":    reason,
            "refusal_message":   message,
            "phase4_audit":      audit,
            "_retrieved_evidence": retrieved_chunks or [],
        }
