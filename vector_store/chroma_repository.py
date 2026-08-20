"""
vector_store/chroma_repository.py
Step 8 of the implementation plan: persistent vector store via ChromaDB,
kept behind a repository abstraction so the database can be swapped later
without touching the rest of the RAG pipeline.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings


class ChromaStrokeRepository:
    def __init__(self, persist_directory: str, collection_name: str = "stroke_rag_kb"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        # embedding_function=None: we always supply our own embeddings
        # (Qwen3-Embedding-0.6B via embeddings/embedder.py), so Chroma's
        # default embedding function is never invoked and no extra model
        # download is required just to store chunks.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunk_ids: List[str],
        embeddings,
        documents: List[str],
        metadatas: List[Dict],
        batch_size: int = 64,
    ) -> None:
        for start in range(0, len(chunk_ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=chunk_ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

    def count(self) -> int:
        return self.collection.count()

    def query(
        self,
        query_embedding,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> Dict:
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )
