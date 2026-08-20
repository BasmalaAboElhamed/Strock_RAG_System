"""
pipeline.py — Stroke RAG System Phase 3 End-to-End Pipeline

Complete pipeline flow:
  USER QUERY
    → RiskScopeClassifier (safety / injection / OOD check)
    → QueryBuilder (spelling normalisation)
    → Qwen3 Query Embedding (MANDATORY — every query)
    → Dense Semantic Retrieval (ChromaDB)
    → BM25 Sparse Retrieval (chunks.jsonl)
    → Hybrid Candidate Set (merge + deduplicate)
    → Cross-Encoder Reranking
    → Evidence Sufficiency Gate (MUST pass before LLM call)
    → Grounded System Prompt
    → LLM Generation (Ollama qwen2.5:7b)
    → Schema Validation
    → Citation Validation
    → Claim/Evidence Validation
    → Recommendation Strength Validation
    → Safety Validation
    → Evidence Status
    → Final Structured Answer

Every arrow above actually executes — no placeholders.
"""

from __future__ import annotations

import logging
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import Any, Dict, List, Optional

from config import (
    EVIDENCE_DISTANCE_THRESHOLD,
    MIN_EVIDENCE_TEXT_LENGTH,
    EVIDENCE_STATUS_INSUFFICIENT,
    RERANKER_TOP_K,
    CANDIDATE_POOL_SIZE,
)
from clinical.risk_scope_classifier import RiskScopeClassifier
from clinical.query_builder         import QueryBuilder
from generation.llm_generator       import QwenGenerator, make_refusal_response
from validation.validators          import OutputValidator

logger = logging.getLogger(__name__)


# ── Evidence sufficiency gate ─────────────────────────────────────────────────

def check_evidence_sufficiency(
    chunks: List[Dict[str, Any]],
    distance_threshold: float = EVIDENCE_DISTANCE_THRESHOLD,
    min_text_length: int = MIN_EVIDENCE_TEXT_LENGTH,
) -> Dict[str, Any]:
    """
    Gate that decides whether retrieved evidence is sufficient to justify
    an LLM call.

    Rules:
      1. At least one chunk must exist.
      2. At least one chunk must have cosine_distance ≤ threshold.
      3. At least one chunk must have meaningful text (> min_text_length chars).

    Args:
        chunks:             Retrieved + reranked EvidenceChunk list.
        distance_threshold: Max acceptable cosine_distance for "relevant".
        min_text_length:    Min text length to consider a chunk non-empty.

    Returns:
        dict with 'sufficient' (bool) and 'reason' (str).

    Threshold justification:
        Chroma cosine distance is in [0, 2].  In-scope questions score ≤ 0.39
        (worst observed Q10 at 0.384).  Distance > 0.45 reliably indicates
        the query is semantically far from all indexed content.
        BM25-only results (where cosine_distance=None) bypass this threshold
        check — they are evaluated by text length only.
    """
    if not chunks:
        return {"sufficient": False, "reason": "No chunks retrieved."}

    # Check for at least one chunk with acceptable distance (dense results)
    dense_chunks = [c for c in chunks if c.get("cosine_distance") is not None]
    bm25_only = len(dense_chunks) == 0

    if dense_chunks:
        best_distance = min(c["cosine_distance"] for c in dense_chunks)
        if best_distance > distance_threshold:
            return {
                "sufficient": False,
                "reason": (
                    f"Best cosine_distance ({best_distance:.4f}) exceeds threshold "
                    f"({distance_threshold}). Query appears to be outside the indexed "
                    f"guideline scope."
                ),
            }

    # Check for non-empty text
    meaningful = [
        c for c in chunks
        if len(str(c.get("text", "")).strip()) >= min_text_length
    ]
    if not meaningful:
        return {
            "sufficient": False,
            "reason": "All retrieved chunks have insufficient text content.",
        }

    return {"sufficient": True, "reason": "Evidence is sufficient."}


# ── Main pipeline class ───────────────────────────────────────────────────────

class StrokeRAGPipeline:
    """
    Full Phase 3 Stroke RAG pipeline.

    Initialisation is expensive (loads embedder + BM25 corpus).
    Instantiate once and call process_query() for each user query.
    """

    def __init__(
        self,
        candidate_pool: int = CANDIDATE_POOL_SIZE,
        final_top_k: int = RERANKER_TOP_K,
        use_reranker: bool = True,
    ):
        # ── Clinical modules ──────────────────────────────────────────────────
        self.classifier   = RiskScopeClassifier()
        self.query_builder = QueryBuilder()

        # ── Embedding model (loaded once) ─────────────────────────────────────
        logger.info("Loading Qwen3-Embedding-0.6B…")
        from embeddings.embedder import Qwen3Embedder
        self.embedder = Qwen3Embedder()

        # ── Hybrid retriever (dense + BM25 + reranker) ────────────────────────
        logger.info("Initialising hybrid retriever…")
        from retrieval.hybrid_retriever import HybridRetriever
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            candidate_pool=candidate_pool,
            final_top_k=final_top_k,
            use_reranker=use_reranker,
        )

        # ── Generation + validation ───────────────────────────────────────────
        self.generator = QwenGenerator()
        self.validator  = OutputValidator()

        self.candidate_pool = candidate_pool
        self.final_top_k    = final_top_k

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a user query through the full Phase 3 pipeline.

        Returns a structured response dict.  NEVER returns None.
        On any failure, returns a standardised refusal/error response.
        """
        # ── STEP 1: Risk / scope classification ──────────────────────────────
        safety_check = self.classifier.analyze_query(query)
        if not safety_check["is_safe"]:
            refusal = make_refusal_response(safety_check["reason"])
            refusal["safety_status"] = (
                f"Refused: {safety_check['risk_category'].replace('_', ' ').title()} — "
                f"{safety_check['reason']}"
            )
            logger.info("Query blocked by classifier: %s", safety_check["risk_category"])
            return refusal

        # ── STEP 2: Query normalisation ───────────────────────────────────────
        clinical_query = self.query_builder.build_clinical_query(query)

        # ── STEP 3–6: Hybrid retrieval (embedding + dense + BM25 + reranking) ─
        logger.info("Running hybrid retrieval for: %s", clinical_query[:80])
        retrieval_output = self.retriever.retrieve(
            clinical_query,
            final_top_k=self.final_top_k,
            candidate_pool=self.candidate_pool,
        )
        final_chunks  = retrieval_output["results"]
        all_candidates = retrieval_output["candidates"]
        retrieval_stats = retrieval_output["retrieval_stats"]

        # ── STEP 7: Evidence sufficiency gate ─────────────────────────────────
        gate = check_evidence_sufficiency(final_chunks)
        if not gate["sufficient"]:
            refusal = make_refusal_response(gate["reason"])
            refusal["_retrieval_stats"] = retrieval_stats
            logger.info("Evidence gate rejected: %s", gate["reason"])
            return refusal

        # ── STEP 8: Grounded LLM generation ──────────────────────────────────
        logger.info("Calling LLM with %d evidence chunks…", len(final_chunks))
        generated = self.generator.generate(clinical_query, final_chunks)

        # ── STEP 9: Full output validation ───────────────────────────────────
        is_valid, validation_report = self.validator.validate_all(generated, final_chunks)

        if not is_valid:
            logger.warning("Validation failed: %s", validation_report)
            refusal = make_refusal_response(
                "Output validation failed — possible schema or citation error"
            )
            refusal["_validation_report"] = validation_report
            refusal["_retrieval_stats"]   = retrieval_stats
            return refusal

        # ── STEP 10: Attach metadata and return ───────────────────────────────
        generated["_retrieved_evidence"] = final_chunks     # evidence visible before generation
        generated["_candidates"]         = all_candidates   # full candidate pool (transparency)
        generated["_retrieval_stats"]    = retrieval_stats
        generated["_validation_report"]  = validation_report

        if "safety_status" not in generated or not generated["safety_status"]:
            generated["safety_status"] = "Supported"

        logger.info("Pipeline completed. Evidence Status: %s", generated.get("evidence_status"))
        return generated

    def retrieve_only(
        self,
        query: str,
        candidate_pool: Optional[int] = None,
        final_top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run retrieval only (without LLM generation).
        Useful for evaluation and evidence inspection.
        """
        clinical_query = self.query_builder.build_clinical_query(query)
        return self.retriever.retrieve(
            clinical_query,
            final_top_k=final_top_k,
            candidate_pool=candidate_pool,
        )
