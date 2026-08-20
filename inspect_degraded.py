"""
inspect_degraded.py — Deep Dive into Degraded Questions (Q3, Q5, Q8, Q10)
"""

import json
from evaluation.retrieval_metrics import load_evaluation_questions
from embeddings.embedder import Qwen3Embedder
from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from retrieval.reranker import Reranker

questions = load_evaluation_questions("evaluation_questions_v2.csv")
embedder = Qwen3Embedder()
dense = DenseRetriever(embedder=embedder)
bm25 = BM25Retriever()
reranker = Reranker()

degraded_qids = ["Q3", "Q5", "Q8", "Q10", "Q6"]

for q in questions:
    qid = q["question_id"]
    if qid not in degraded_qids:
        continue
    query = q["question"]
    raw_exp = q.get("expected_chunk_ids", q.get("expected_chunk_id", ""))
    expected_ids = set(c.strip() for c in raw_exp.split(";") if c.strip())

    dense_res = dense.retrieve(query, top_k=5)
    bm25_res = bm25.retrieve(query, top_k=5)

    seen = set()
    merged = []
    for c in dense_res + bm25_res:
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            merged.append(c)

    reranked = reranker.rerank(query, merged, top_k=len(merged))

    print("=" * 80)
    print(f"QUERY {qid}: {query}")
    print(f"EXPECTED CHUNKS: {sorted(expected_ids)}")
    print("=" * 80)
    print("\nDENSE TOP-5:")
    for i, c in enumerate(dense_res, 1):
        is_exp = c["chunk_id"] in expected_ids
        print(f"  Rank {i}: {c['chunk_id']} (dist: {c['cosine_distance']}, Expected: {is_exp})")

    print("\nBM25 TOP-5:")
    for i, c in enumerate(bm25_res, 1):
        is_exp = c["chunk_id"] in expected_ids
        print(f"  Rank {i}: {c['chunk_id']} (BM25: {c.get('bm25_score')}, Expected: {is_exp})")

    print("\nRERANKED RESULTS (TOP-5):")
    for i, c in enumerate(reranked[:5], 1):
        is_exp = c["chunk_id"] in expected_ids
        print(f"  Rank {i}: {c['chunk_id']} (Score: {c.get('reranker_score')}, Expected: {is_exp})")
        print(f"    Section: {c.get('section')}, Page: {c.get('page')}")
        print(f"    Text snippet: {c.get('text', '')[:250]}...\n")
