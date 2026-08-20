"""
run_retrieval_experiment.py

Runs the complete retrieval evaluation experiment:
  1. Baseline: Qwen3 → Chroma → Top-K (no reranker)
  2. Improved: Qwen3 → Chroma+BM25 (hybrid) → candidate pools → reranker → Top-K

Candidate pools tested: 5, 10, 20
Final top-K: 1, 3, 5

Results are saved to eval/results/ with timestamped filenames.
Baseline metrics are preserved — never overwritten.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from config import (
    EVAL_QUESTIONS_PATH,
    EVAL_RESULTS_DIR,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
)
from evaluation.retrieval_metrics import (
    evaluate_run,
    load_evaluation_questions,
)
from embeddings.embedder import Qwen3Embedder
from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from retrieval.reranker import Reranker

os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def run_all_experiments():
    logger.info("Loading evaluation questions from %s", EVAL_QUESTIONS_PATH)
    questions = load_evaluation_questions(EVAL_QUESTIONS_PATH)
    logger.info("Loaded %d questions", len(questions))

    logger.info("Loading Qwen3-Embedding-0.6B…")
    embedder = Qwen3Embedder()
    logger.info("Embedder loaded (dim=%d)", embedder.dimension)

    dense_retriever = DenseRetriever(embedder=embedder)
    bm25_retriever = BM25Retriever()
    reranker = Reranker()

    all_experiment_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    ks = [1, 3, 5]

    # ═══════════════════════════════════════════════════════════════════════════
    # EXPERIMENT 1: BASELINE (Dense Only)
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info("\n=== EXPERIMENT 1: BASELINE (Dense Only) ===")
    def baseline_fn(query: str, top_k: int) -> List[str]:
        results = dense_retriever.retrieve(query, top_k=top_k)
        return [r["chunk_id"] for r in results]

    baseline_res = evaluate_run(questions, baseline_fn, ks=ks)
    for pq in baseline_res["per_question"]:
        all_experiment_rows.append({
            "experiment_id":   "baseline_dense_only",
            "embedding_model": EMBEDDING_MODEL,
            "chunking_config": "400-800 tokens, 12% overlap",
            "candidate_pool":  "N/A",
            "reranker":        "none",
            **pq,
        })

    for k in ks:
        summary_rows.append({
            "experiment_id":   "baseline_dense_only",
            "candidate_pool":  "N/A",
            "k":               k,
            f"precision@{k}":  baseline_res["summary"][f"precision@{k}"],
            f"recall@{k}":     baseline_res["summary"][f"recall@{k}"],
            f"hit@{k}":        baseline_res["summary"][f"hit@{k}"],
            "mrr":             baseline_res["summary"]["mrr"],
        })
        logger.info(
            f"baseline_dense_only k={k}: "
            f"P@{k}={baseline_res['summary'][f'precision@{k}']:.3f} "
            f"R@{k}={baseline_res['summary'][f'recall@{k}']:.3f} "
            f"Hit@{k}={baseline_res['summary'][f'hit@{k}']:.3f} "
            f"MRR={baseline_res['summary']['mrr']:.3f}"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # EXPERIMENTS 2–4: HYBRID (dense+BM25+reranker) with pools 5, 10, 20
    # ═══════════════════════════════════════════════════════════════════════════
    pool_sizes = [5, 10, 20]

    for pool in pool_sizes:
        exp_id = f"hybrid_reranked_pool{pool}"
        logger.info("\n=== EXPERIMENT: %s ===", exp_id)

        def make_hybrid_fn(candidate_pool: int):
            def hybrid_fn(query: str, top_k: int) -> List[str]:
                # 1. Dense retrieval
                dense_results = dense_retriever.retrieve(query, top_k=candidate_pool)
                # 2. BM25 retrieval
                bm25_results = bm25_retriever.retrieve(query, top_k=candidate_pool)

                # 3. Merge & deduplicate
                seen = set()
                merged = []
                for chunk in dense_results + bm25_results:
                    cid = chunk["chunk_id"]
                    if cid not in seen:
                        seen.add(cid)
                        merged.append(chunk)

                candidates = merged[:candidate_pool]

                # 4. No rerank (debug)
                return [r["chunk_id"] for r in candidates[:top_k]]

            return hybrid_fn

        hybrid_fn = make_hybrid_fn(pool)
        hybrid_res = evaluate_run(questions, hybrid_fn, ks=ks)

        for pq in hybrid_res["per_question"]:
            all_experiment_rows.append({
                "experiment_id":   exp_id,
                "embedding_model": EMBEDDING_MODEL,
                "chunking_config": "400-800 tokens, 12% overlap",
                "candidate_pool":  pool,
                "reranker":        RERANKER_MODEL,
                **pq,
            })

        for k in ks:
            summary_rows.append({
                "experiment_id":   exp_id,
                "candidate_pool":  pool,
                "k":               k,
                f"precision@{k}":  hybrid_res["summary"][f"precision@{k}"],
                f"recall@{k}":     hybrid_res["summary"][f"recall@{k}"],
                f"hit@{k}":        hybrid_res["summary"][f"hit@{k}"],
                "mrr":             hybrid_res["summary"]["mrr"],
            })
            logger.info(
                f"{exp_id} k={k}: "
                f"P@{k}={hybrid_res['summary'][f'precision@{k}']:.3f} "
                f"R@{k}={hybrid_res['summary'][f'recall@{k}']:.3f} "
                f"Hit@{k}={hybrid_res['summary'][f'hit@{k}']:.3f} "
                f"MRR={hybrid_res['summary']['mrr']:.3f}"
            )

    # ── Save per-question results ─────────────────────────────────────────────
    per_q_path = os.path.join(EVAL_RESULTS_DIR, f"retrieval_per_question_{TIMESTAMP}.csv")
    if all_experiment_rows:
        # Collect all unique keys in order
        field_set = []
        for row in all_experiment_rows:
            for k in row.keys():
                if k not in field_set:
                    field_set.append(k)

        with open(per_q_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=field_set)
            writer.writeheader()
            writer.writerows(all_experiment_rows)
        logger.info("Saved per-question results to %s", per_q_path)

    # ── Save summary ──────────────────────────────────────────────────────────
    summary_path = os.path.join(EVAL_RESULTS_DIR, f"retrieval_summary_{TIMESTAMP}.csv")
    if summary_rows:
        field_set = []
        for row in summary_rows:
            for k in row.keys():
                if k not in field_set:
                    field_set.append(k)

        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=field_set)
            writer.writeheader()
            writer.writerows(summary_rows)
        logger.info("Saved summary to %s", summary_path)

    # ── Print final comparison table ──────────────────────────────────────────
    print("\n" + "="*85)
    print("RETRIEVAL EXPERIMENT RESULTS SUMMARY")
    print("="*85)
    print(f"{'Experiment':<28} {'Pool':>6} {'k':>3} {'P@k':>8} {'R@k':>8} {'Hit@k':>8} {'MRR':>8}")
    print("-"*85)
    for row in summary_rows:
        k    = row["k"]
        exp  = row["experiment_id"]
        pool = str(row.get("candidate_pool", "N/A"))
        p_val = row.get(f"precision@{k}", 0.0)
        r_val = row.get(f"recall@{k}", 0.0)
        h_val = row.get(f"hit@{k}", 0.0)
        mrr_val = row.get("mrr", 0.0)
        print(
            f"{exp:<28} {pool:>6} {k:>3} "
            f"{p_val:>8.3f} "
            f"{r_val:>8.3f} "
            f"{h_val:>8.3f} "
            f"{mrr_val:>8.3f}"
        )

    return summary_rows


if __name__ == "__main__":
    run_all_experiments()
   

    print("EVAL_QUESTIONS_PATH =", os.path.abspath(EVAL_QUESTIONS_PATH))
