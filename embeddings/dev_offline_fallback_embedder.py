"""
embeddings/dev_offline_fallback_embedder.py

DEVELOPMENT / OFFLINE-TESTING UTILITY ONLY.
This is NOT the production embedding model for the project (that is
Qwen3-Embedding-0.6B, see embeddings/embedder.py).

Its only purpose is to let the ingestion -> chunking -> vector-store ->
query pipeline be built, wired together, and sanity-tested end-to-end on
a machine/sandbox that has no internet access to Hugging Face (so the
real Qwen3-Embedding-0.6B weights cannot be downloaded yet). It exposes
the exact same interface as Qwen3Embedder (encode_documents / encode_query)
so every other module is unaware of which one is plugged in.

Swap this for embeddings.embedder.Qwen3Embedder as soon as the notebook is
run on a machine with internet access (or a machine where the model has
already been pulled through Ollama / cached locally) -- no other pipeline
code needs to change.
"""

from __future__ import annotations

from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class OfflineTfidfEmbedder:
    def __init__(self, max_features: int = 4096):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._fitted = False
        self.dimension = max_features

    def fit_on_corpus(self, texts: List[str]) -> None:
        self.vectorizer.fit(texts)
        self._fitted = True
        self.dimension = len(self.vectorizer.vocabulary_)

    def _normalize(self, matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def encode_documents(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        if not self._fitted:
            self.fit_on_corpus(texts)
        matrix = self.vectorizer.transform(texts).toarray().astype("float32")
        return self._normalize(matrix)

    def encode_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Fit the embedder on the document corpus first.")
        vec = self.vectorizer.transform([query]).toarray().astype("float32")
        return self._normalize(vec)[0]
