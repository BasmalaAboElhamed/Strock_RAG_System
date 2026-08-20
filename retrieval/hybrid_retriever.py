"""
retrieval/hybrid_retriever.py

Hybrid retrieval: combines Dense (Qwen3-Embedding + ChromaDB) and BM25 results
into a single merged candidate pool, then applies reranking.

Architecture:
    Qwen3 Query Embedding
         |
    Dense Retrieval (ChromaDB top-N)     BM25 Retrieval (chunks.jsonl top-N)
         |                                    |
         +──────────── merge ─────────────────+
                           |
                   Deduplicated Candidate Pool
                           |
                       Re-ranker
                           |
                    Final Top-K chunks

Metadata is fully preserved through each stage.
No score is silently dropped or relabelled.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Any, Optional

from config import (
    RETRIEVAL_TOP_K_DENSE,
    RETRIEVAL_TOP_K_SPARSE,
    CANDIDATE_POOL_SIZE,
    RERANKER_TOP_K,
)
from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from retrieval.reranker import Reranker


class HybridRetriever:
    """
    Combines dense + BM25 retrieval and applies cross-encoder reranking.

    The retriever is initialised once and then called per query at runtime.
    """

    def __init__(
        self,
        embedder,
        dense_top_k: int = RETRIEVAL_TOP_K_DENSE,
        sparse_top_k: int = RETRIEVAL_TOP_K_SPARSE,
        candidate_pool: int = CANDIDATE_POOL_SIZE,
        final_top_k: int = RERANKER_TOP_K,
        use_reranker: bool = True,
    ):
        self.dense_retriever  = DenseRetriever(embedder=embedder)
        self.bm25_retriever   = BM25Retriever()
        self.reranker         = Reranker() if use_reranker else None
        self.dense_top_k      = dense_top_k
        self.sparse_top_k     = sparse_top_k
        self.candidate_pool   = candidate_pool
        self.final_top_k      = final_top_k

    def retrieve(
        self,
        query: str,
        final_top_k: Optional[int] = None,
        candidate_pool: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run the full hybrid retrieval pipeline.

        Returns a dict with:
          - 'candidates': full merged candidate pool (before reranking)
          - 'results':    final top-k chunks after reranking (or top-k by distance
                          if reranker is disabled)
          - 'retrieval_stats': diagnostic information
        """
        k_final = final_top_k if final_top_k is not None else self.final_top_k
        pool    = candidate_pool if candidate_pool is not None else self.candidate_pool

        # 1. Dense retrieval
        dense_results = self.dense_retriever.retrieve(query, top_k=pool)

        # 2. BM25 retrieval
        bm25_results = self.bm25_retriever.retrieve(query, top_k=pool)

        # 3. Merge and deduplicate — keep first occurrence (dense first, then BM25)
        seen_ids: set = set()
        merged: List[Dict[str, Any]] = []
        for chunk in dense_results + bm25_results:
            cid = chunk["chunk_id"]
            if cid not in seen_ids:
                seen_ids.add(cid)
                merged.append(chunk)
            else:
                # Update existing entry with bm25_score if it came from BM25
                if chunk.get("bm25_score") is not None:
                    for existing in merged:
                        if existing["chunk_id"] == cid:
                            existing["bm25_score"] = chunk["bm25_score"]
                            break

        # Limit candidate pool
        candidates = merged[:pool]

        # 4. Reranking
        if self.reranker is not None and len(candidates) > 0:
            ranked = self.reranker.rerank(query, candidates, top_k=k_final)
        else:
            # Fall back: sort by cosine_distance (dense score), take top k_final
            dense_only = [c for c in candidates if c.get("cosine_distance") is not None]
            dense_only.sort(key=lambda x: x["cosine_distance"])
            ranked = dense_only[:k_final]
            for i, chunk in enumerate(ranked, start=1):
                chunk["rank"] = i
                chunk["reranker_score"] = None

        retrieval_stats = {
            "dense_candidates": len(dense_results),
            "bm25_candidates": len(bm25_results),
            "merged_candidates": len(candidates),
            "final_top_k": len(ranked),
            "reranker_used": self.reranker is not None,
        }

        return {
            "candidates": candidates,
            "results": ranked,
            "retrieval_stats": retrieval_stats,
        }
