"""
diagnose_retrieval.py — Detailed Diagnostic Script for Retrieval Comparison
"""

import json
from evaluation.retrieval_metrics import load_evaluation_questions
from embeddings.embedder import Qwen3Embedder
from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from retrieval.reranker import Reranker

questions = load_evaluation_questions("evaluation_questions_v2.csv")
embedder = Qwen3Embedder()
dense_retriever = DenseRetriever(embedder=embedder)
bm25_retriever = BM25Retriever()
reranker = Reranker()

print("=" * 90)
print("DETAILED DIAGNOSTIC RUN ACROSS ALL 10 EVALUATION QUESTIONS")
print("=" * 90)

table_rows = []

for q in questions:
    qid = q["question_id"]
    query = q["question"]
    raw_exp = q.get("expected_chunk_ids", q.get("expected_chunk_id", ""))
    expected_ids = set(c.strip() for c in raw_exp.split(";") if c.strip())

    # 1. Dense top-5
    dense_res = dense_retriever.retrieve(query, top_k=5)
    dense_ids = [c["chunk_id"] for c in dense_res]
    dense_dists = [round(c["cosine_distance"], 4) for c in dense_res]

    # 2. BM25 top-5
    bm25_res = bm25_retriever.retrieve(query, top_k=5)
    bm25_ids = [c["chunk_id"] for c in bm25_res]
    bm25_scores = [round(c.get("bm25_score", 0.0), 2) for c in bm25_res]

    # 3. Merged candidate pool (dense + BM25, deduplicated)
    seen = set()
    merged_pool = []
    for c in dense_res + bm25_res:
        cid = c["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            merged_pool.append(c)
    merged_ids = [c["chunk_id"] for c in merged_pool]

    # 4. Reranked results
    reranked = reranker.rerank(query, merged_pool, top_k=len(merged_pool))
    reranked_ids = [c["chunk_id"] for c in reranked]
    reranker_scores = [c.get("reranker_score") for c in reranked]

    def get_rank(cids):
        for i, cid in enumerate(cids, 1):
            if cid in expected_ids:
                return i
        return None

    d_rank = get_rank(dense_ids)
    b_rank = get_rank(bm25_ids)
    m_rank = get_rank(merged_ids)
    r_rank = get_rank(reranked_ids)

    # Check top-1 chunk info
    top1_dense = dense_ids[0] if dense_ids else None
    top1_rerank = reranked_ids[0] if reranked_ids else None

    table_rows.append({
        "qid": qid,
        "query": query,
        "expected": list(expected_ids),
        "dense_rank": d_rank,
        "merged_rank": m_rank,
        "reranked_rank": r_rank,
        "dense_top1": top1_dense,
        "rerank_top1": top1_rerank,
        "d_rank_val": d_rank or 999,
        "r_rank_val": r_rank or 999,
    })

    print(f"\n[{qid}] {query}")
    print(f"  Expected Chunks:       {sorted(expected_ids)}")
    print(f"  Dense Top-5:           {dense_ids} -> Rank: {d_rank}")
    print(f"  Dense Distances:       {dense_dists}")
    print(f"  BM25 Top-5:            {bm25_ids} -> Rank: {b_rank}")
    print(f"  BM25 Scores:           {bm25_scores}")
    print(f"  Merged Pool (N={len(merged_ids)}):     {merged_ids} -> Rank: {m_rank}")
    print(f"  Reranked Top-5:        {reranked_ids[:5]} -> Rank: {r_rank}")
    print(f"  Reranker Scores (Top-5): {reranker_scores[:5]}")
    if d_rank == 1 and r_rank != 1:
        print(f"  >>> DEGRADED: Rank 1 -> Rank {r_rank} (Reranker chose '{top1_rerank}' instead of expected)")
    elif d_rank != 1 and r_rank == 1:
        print(f"  >>> IMPROVED: Rank {d_rank} -> Rank 1")
    elif d_rank == r_rank:
        print(f"  === UNCHANGED: Rank {d_rank}")

print("\n" + "=" * 90)
print("SUMMARY COMPARISON TABLE")
print("=" * 90)
print(f"{'QID':<5} {'Expected Chunk(s)':<48} {'Dense':<7} {'Merged':<8} {'Reranked':<10} {'Impact'}")
print("-" * 90)
for r in table_rows:
    exp_str = ", ".join(r["expected"])
    if len(exp_str) > 46:
        exp_str = exp_str[:43] + "..."
    d_str = str(r["dense_rank"]) if r["dense_rank"] is not None else ">5"
    m_str = str(r["merged_rank"]) if r["merged_rank"] is not None else ">Pool"
    r_str = str(r["reranked_rank"]) if r["reranked_rank"] is not None else ">Pool"
    
    if r["dense_rank"] == 1 and r["reranked_rank"] != 1:
        impact = f"DEGRADED (1 -> {r_str})"
    elif (r["dense_rank"] is None or r["dense_rank"] > 1) and r["reranked_rank"] == 1:
        impact = f"IMPROVED ({d_str} -> 1)"
    elif r["dense_rank"] == r["reranked_rank"]:
        impact = "UNCHANGED"
    else:
        impact = f"SHIFTED ({d_str} -> {r_str})"
        
    print(f"{r['qid']:<5} {exp_str:<48} {d_str:<7} {m_str:<8} {r_str:<10} {impact}")

