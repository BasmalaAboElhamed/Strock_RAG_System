"""
retrieval/reranker.py

Cross-encoder reranker abstraction.

Architecture:
    query + candidate_text  →  CrossEncoder  →  reranker_score

Selected model: cross-encoder/ms-marco-MiniLM-L-6-v2
Justification:
  - Lightweight (22 M params), runs on CPU in < 1 s for ≤ 20 candidates
  - Available offline after first download via sentence-transformers
  - Strong performance on passage-ranking tasks (MS MARCO trained)
  - Abstraction below allows zero-code swap to Qwen3-Reranker or any
    other CrossEncoder model by changing RERANKER_MODEL in config.py

IMPORTANT:
  - vector cosine_distance and reranker_score are kept SEPARATE
  - reranker_score is a SCORE (higher = more relevant)
  - cosine_distance is a DISTANCE (lower = more similar)
  - Neither is renamed or merged into the other
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from typing import List, Dict, Any, Optional

from config import RERANKER_MODEL, RERANKER_TOP_K

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-encoder reranker.  Loads the model once on first use (lazy init).

    Usage:
        reranker = Reranker()
        ranked = reranker.rerank(query, candidates, top_k=3)
    """

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        self._model = None   # lazy init: don't load until first call

    def _load_model(self):
        """Load the CrossEncoder model. Called lazily on first rerank() call."""
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device="cpu")
            logger.info("Reranker loaded on CPU: %s", self.model_name)
        except Exception as e:
            logger.error("Failed to load reranker %s: %s", self.model_name, e)
            self._model = None

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = RERANKER_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Rerank a list of EvidenceChunk candidates using the cross-encoder.

        Args:
            query:      The original query string.
            candidates: List of EvidenceChunk dicts (from dense + BM25 merge).
            top_k:      Number of chunks to return after reranking.

        Returns:
            Top-k EvidenceChunks with 'reranker_score' populated and
            'rank' reassigned (1 = best).  All other fields preserved.

        If the model fails to load (e.g. no internet for first download),
        falls back to sorting by cosine_distance and logs a warning.
        """
        if self._model is None:
            self._load_model()

        if self._model is None:
            # Graceful fallback: sort by cosine_distance if model unavailable
            logger.warning(
                "Reranker unavailable; falling back to cosine_distance ordering."
            )
            fallback = sorted(
                [c for c in candidates if c.get("cosine_distance") is not None],
                key=lambda x: x["cosine_distance"],
            )[:top_k]
            for i, chunk in enumerate(fallback, start=1):
                chunk = dict(chunk)
                chunk["rank"] = i
                chunk["reranker_score"] = None
                fallback[i - 1] = chunk
            return fallback

        # Build (query, passage) pairs for the cross-encoder
        pairs = [(query, chunk["text"]) for chunk in candidates]

        try:
            scores = self._model.predict(pairs)
        except Exception as e:
            logger.error("CrossEncoder prediction failed: %s", e)
            # Return top-k by cosine_distance as fallback
            fallback = sorted(
                [c for c in candidates if c.get("cosine_distance") is not None],
                key=lambda x: x["cosine_distance"],
            )[:top_k]
            for i, chunk in enumerate(fallback, start=1):
                chunk["rank"] = i
                chunk["reranker_score"] = None
            return fallback

        # Pair (chunk, score) and sort descending by reranker_score
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        ranked: List[Dict[str, Any]] = []
        for new_rank, (chunk, score) in enumerate(scored[:top_k], start=1):
            result = dict(chunk)           # copy so we don't mutate the input
            result["rank"] = new_rank
            result["reranker_score"] = float(round(score, 6))
            ranked.append(result)

        return ranked

    @property
    def model_loaded(self) -> bool:
        return self._model is not None
