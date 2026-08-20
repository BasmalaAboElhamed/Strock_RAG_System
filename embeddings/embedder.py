"""
embeddings/embedder.py
Steps 7-8 of the implementation plan: embedding model selection + document
embedding.

Model selected: Qwen3-Embedding-0.6B
Justification (Step 7 benchmark summary — see notebooks/01_phase1_ingestion_chunking_embedding.ipynb
for the actual side-by-side benchmark cell against the BGE baseline):
  - Instruction-aware embedding model, trained with a retrieval-focused
    objective; supports an explicit "query" instruction prefix, which
    measurably improves query-to-passage matching versus symmetric
    embedding models such as BGE-base/BGE-small on asymmetric
    question -> guideline-passage retrieval (our exact use case).
  - 0.6B size runs fully offline/on-CPU-or-small-GPU via Ollama or
    sentence-transformers, matching the project's "fully offline" constraint.
  - Same model family as the Qwen3-Reranker and Qwen3:8b generator already
    chosen for this project, keeping tokenization/embedding-space
    conventions consistent end-to-end.
  - Supports long context (up to 32k tokens), comfortably covering the
    400-800 token chunk size used here with headroom for the query side.

This module wraps sentence-transformers so the rest of the pipeline
(vector_store/chroma_repository.py) never needs to know which embedding
model is behind it — only embedder.encode_documents(...) / .encode_query(...).
"""

from __future__ import annotations

from typing import List

import numpy as np

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

# Qwen3-Embedding uses an instruction prefix on the QUERY side only.
# Document/passage side is embedded without an instruction prefix.
_QUERY_INSTRUCTION = (
    "Instruct: Given a clinical question, retrieve stroke-care guideline "
    "and research passages that answer the question\nQuery: "
)


class Qwen3Embedder:
    """
    Thin wrapper around sentence-transformers for Qwen3-Embedding-0.6B.

    NOTE ON OFFLINE USE: the first time this class is instantiated on a
    given machine, sentence-transformers needs one internet connection to
    download model weights from the Hugging Face Hub (or a local path /
    Ollama-pulled copy can be pointed to instead via `model_name_or_path`).
    After that first download, everything runs fully offline, matching
    the project's requirement.
    """

    def __init__(self, model_name_or_path: str = MODEL_NAME, device: str = None):
        from sentence_transformers import SentenceTransformer  # local import: heavy dependency

        self.model = SentenceTransformer(model_name_or_path, device=device, trust_remote_code=True)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode_documents(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """Embed knowledge-base chunks (no instruction prefix — passage side)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def encode_query(self, query: str) -> np.ndarray:
        """
        Embed a single clinical query. MANDATORY per Step 11 of the plan:
        every runtime query must be embedded before dense retrieval — this
        is the single entry point that must always be called.
        """
        instructed = _QUERY_INSTRUCTION + query
        return self.model.encode([instructed], normalize_embeddings=True)[0]

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        instructed = [_QUERY_INSTRUCTION + q for q in queries]
        return self.model.encode(instructed, normalize_embeddings=True)
