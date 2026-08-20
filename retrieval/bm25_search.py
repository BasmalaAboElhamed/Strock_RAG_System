"""
retrieval/bm25_search.py

BM25 sparse retrieval over the chunks.jsonl corpus.

BM25 complements dense retrieval by excelling at exact terminology matching
(e.g. "LMWH", "heparin 5000 units", "NIHSS") where semantic embeddings may
dilute signal.  This is especially important for Q6 (DVT prophylaxis dosage)
where the answer text starts mid-sentence with "heparin 5000 units SC q8–12hr"
and the section label is "Urinary tract infections" — a section/boundary
mismatch that dense retrieval penalises but BM25 ignores.

Uses rank-bm25 (BM25Okapi).  The corpus is loaded once at init time.
"""

from __future__ import annotations

import json
import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Any

from rank_bm25 import BM25Okapi

from config import CHUNKS_JSONL_PATH, RETRIEVAL_TOP_K_SPARSE
from retrieval.dense_search import make_evidence_chunk


# ── Medical spelling normalisation ────────────────────────────────────────────
# Normalise common US/UK medical spelling variants so BM25 tokenisation
# matches across both conventions.  Applied to both corpus and query.
_SPELLING_MAP: List[tuple] = [
    (r"\bhemorrhag",  "haemorrhag"),
    (r"\bhemorrhag",  "haemorrhag"),
    (r"\banem",       "anaem"),
    (r"\besophag",    "oesophag"),
    (r"\bpediatr",    "paediatr"),
    (r"\bfavor",      "favour"),
    (r"\bcolor\b",    "colour"),
    (r"\bdyspnea\b",  "dyspnoea"),
    (r"\bedema\b",    "oedema"),
]


def _normalise_spelling(text: str) -> str:
    for pattern, replacement in _SPELLING_MAP:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _tokenise(text: str) -> List[str]:
    """
    Lightweight tokeniser: lowercase, normalise spelling, split on
    non-alphanumeric.  Preserves medical abbreviations (NIHSS, LMWH, etc.)
    as single tokens.
    """
    text = _normalise_spelling(text.lower())
    tokens = re.findall(r"[a-z0-9]+", text)
    return [t for t in tokens if len(t) > 1]  # drop single chars (noise)


class BM25Retriever:
    """
    BM25 sparse retrieval over the chunks.jsonl corpus.

    The corpus is loaded at init; retrieval is fully offline/in-memory.
    """

    def __init__(self, chunks_path: str = CHUNKS_JSONL_PATH):
        self.chunks: List[Dict[str, Any]] = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))

        # tokenise the TEXT field; section_title is also included for better
        # coverage of headings (helps when query uses exact section terminology)
        corpus = [
            _tokenise(c.get("text", "") + " " + c.get("section_title", ""))
            for c in self.chunks
        ]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K_SPARSE,
    ) -> List[Dict[str, Any]]:
        """
        Run BM25 retrieval and return top_k results as EvidenceChunk dicts.

        BM25 scores are NOT cosine distances.  They are stored in the
        'bm25_score' field and cosine_distance is set to None so the hybrid
        layer can clearly distinguish them.
        """
        tokens = _tokenise(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)  # numpy array, one score per chunk

        # Get indices sorted by descending BM25 score
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            c = self.chunks[idx]
            chunk = make_evidence_chunk(
                rank=rank,
                chunk_id=c.get("chunk_id", ""),
                document_id=c.get("document_id", ""),
                document_name=c.get("document_name", ""),
                section_title=c.get("section_title", ""),
                page_number=int(c.get("page_number", 0)),
                publication_year=int(c.get("publication_year", 0)),
                source_type=c.get("source_type", ""),
                text=c.get("text", ""),
                cosine_distance=float("inf"),  # BM25 has no cosine distance
            )
            # Overwrite cosine_distance with explicit None; add bm25_score
            chunk["cosine_distance"] = None
            chunk["bm25_score"] = float(round(scores[idx], 6))
            results.append(chunk)

        return results
