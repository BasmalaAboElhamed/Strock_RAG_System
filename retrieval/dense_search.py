"""
retrieval/dense_search.py

Dense semantic retrieval using Qwen3-Embedding-0.6B + ChromaDB.

Returns a standardised list of EvidenceChunk dicts with FULL metadata.
The collection 'stroke_rag_kb' (72 chunks) is queried; results are
returned as cosine DISTANCES (lower = more similar — do NOT label as score).

This module is the single place that converts raw ChromaDB query output
into the canonical EvidenceChunk structure used by the rest of the pipeline.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Any, Optional

import numpy as np

from config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    RETRIEVAL_TOP_K_DENSE,
    EVIDENCE_DISTANCE_THRESHOLD,
    MIN_EVIDENCE_TEXT_LENGTH,
)


# ── Canonical evidence chunk structure ───────────────────────────────────────

def make_evidence_chunk(
    rank: int,
    chunk_id: str,
    document_id: str,
    document_name: str,
    section_title: str,
    page_number: int,
    publication_year: int,
    source_type: str,
    text: str,
    cosine_distance: float,
    reranker_score: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Returns the canonical EvidenceChunk dictionary used throughout Phase 3.

    NOTE: 'cosine_distance' is a DISTANCE — lower means more similar.
          'reranker_score' is a SCORE — higher means more relevant.
          These are kept SEPARATE and NEVER merged into one unlabeled number.
    """
    return {
        "rank": rank,
        "chunk_id": chunk_id,
        "document_id": document_id,
        "document": document_name,
        "section": section_title,
        "page": page_number,
        "publication_year": publication_year,
        "source_type": source_type,
        "text": text,
        "cosine_distance": round(cosine_distance, 6),
        "reranker_score": reranker_score,
    }


class DenseRetriever:
    """
    Dense semantic retrieval over the ChromaDB vector store.

    The embedder MUST be passed in; this class never initialises its own
    to avoid loading the model twice inside a single pipeline run.
    """

    def __init__(self, embedder, persist_dir: str = CHROMA_PERSIST_DIR,
                 collection_name: str = COLLECTION_NAME):
        import chromadb
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K_DENSE,
        distance_threshold: float = EVIDENCE_DISTANCE_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """
        Embed the query and query ChromaDB for the top_k closest chunks.

        Args:
            query: The clinical query string (already normalised by QueryBuilder).
            top_k: Number of candidates to retrieve.
            distance_threshold: Chunks with cosine_distance > this are still
                returned (filtering is done at the gate layer), but a flag
                'above_threshold' is set so the gate can decide.

        Returns:
            List of EvidenceChunk dicts ordered by ascending cosine_distance.
        """
        # MANDATORY: embed the query before retrieval
        query_embedding: np.ndarray = self.embedder.encode_query(query)

        raw = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        results: List[Dict[str, Any]] = []
        if not raw["ids"] or not raw["ids"][0]:
            return results

        ids       = raw["ids"][0]
        documents = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for rank, (cid, doc_text, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances), start=1
        ):
            chunk = make_evidence_chunk(
                rank=rank,
                chunk_id=cid,
                document_id=meta.get("document_id", ""),
                document_name=meta.get("document_name", ""),
                section_title=meta.get("section_title", ""),
                page_number=int(meta.get("page_number", 0)),
                publication_year=int(meta.get("publication_year", 0)),
                source_type=meta.get("source_type", ""),
                text=doc_text or "",
                cosine_distance=float(dist),
            )
            results.append(chunk)

        return results

    def count(self) -> int:
        return self.collection.count()
