"""
evaluation/retrieval_metrics.py

SET-BASED retrieval metrics for the Stroke RAG evaluation.

Metric definitions (from Phase 2 fix — PHASE2_FIXES.md):

  Precision@K = (number of relevant chunks in top-K) / K
    - Uses the FULL acceptable set (not just one expected chunk)
    - Averaged across all evaluation questions

  Recall@K = (number of relevant chunks in top-K) / (total relevant chunks for question)

  Hit@K = 1 if any relevant chunk appears in top-K, else 0
    - Averaged across questions (= Hit Rate@K)

  MRR (Mean Reciprocal Rank):
    MRR = mean over questions of (1 / rank of first relevant chunk)
    = 0 if no relevant chunk appears in top-K

The baseline (Phase 2) used the WRONG formula:
    precision_sum += (1.0 / k) if hit else 0
This was mathematically capped at 1/k regardless of how good the retriever was.
The correct set-based formula is used here.

Baseline metrics (from retrieval_results.csv, corrected ground truth):
  Precision@1 = 1.000  (9/10 questions get the right chunk at rank 1)
  Precision@3 = 0.333
  Precision@5 = 0.280
  Hit@5       = 1.000
  MRR         = 1.000
"""

from __future__ import annotations

import csv
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


# ── Core metric functions ─────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Precision@K = |relevant ∩ top-K retrieved| / K

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs (rank 1 first).
        relevant_ids:  Set of all acceptable chunk IDs for this question.
        k:             Cutoff rank.
    """
    top_k = retrieved_ids[:k]
    hits  = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Recall@K = |relevant ∩ top-K retrieved| / |relevant|
    """
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits  = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def hit_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> int:
    """
    Hit@K = 1 if any relevant chunk appears in top-K, else 0.
    """
    top_k = retrieved_ids[:k]
    return int(any(cid in relevant_ids for cid in top_k))


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
    """
    Reciprocal Rank = 1 / rank_of_first_relevant_chunk.
    Returns 0 if no relevant chunk is retrieved.
    """
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


# ── Evaluation runner ─────────────────────────────────────────────────────────

def evaluate_run(
    questions: List[Dict[str, Any]],
    retrieval_fn,
    ks: List[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """
    Run retrieval evaluation over a question set.

    Args:
        questions:    List of question dicts with keys:
                        'question_id', 'question', 'expected_chunk_ids'
                      expected_chunk_ids is a semicolon-separated string OR a list.
        retrieval_fn: Callable(query: str, top_k: int) → List[chunk_id strings]
                      Should return chunk_ids in ranked order.
        ks:           List of K values to evaluate.

    Returns:
        Dict with per-question results and aggregate metrics.
    """
    per_question: List[Dict[str, Any]] = []
    aggregates: Dict[int, Dict[str, List[float]]] = {
        k: {"precision": [], "recall": [], "hit": [], "rr": []}
        for k in ks
    }

    max_k = max(ks)

    for q in questions:
        qid   = q.get("question_id", "?")
        query = q.get("question", "")

        # Parse expected chunk IDs (may be semicolon-separated string or list)
        raw_expected = q.get("expected_chunk_ids", q.get("expected_chunk_id", ""))
        if isinstance(raw_expected, str):
            relevant_ids = set(c.strip() for c in raw_expected.split(";") if c.strip())
        else:
            relevant_ids = set(str(c).strip() for c in raw_expected if c)

        # Retrieve top-max_k
        try:
            retrieved_ids = retrieval_fn(query, max_k)
        except Exception as e:
            retrieved_ids = []
            print(f"  [WARN] Retrieval failed for {qid}: {e}")

        q_result: Dict[str, Any] = {
            "question_id": qid,
            "question":    query,
            "expected_chunk_ids": sorted(relevant_ids),
            "retrieved_chunk_ids": retrieved_ids,
        }

        for k in ks:
            p = precision_at_k(retrieved_ids, relevant_ids, k)
            r = recall_at_k(retrieved_ids, relevant_ids, k)
            h = hit_at_k(retrieved_ids, relevant_ids, k)
            rr = reciprocal_rank(retrieved_ids, relevant_ids)

            q_result[f"precision@{k}"] = round(p, 4)
            q_result[f"recall@{k}"]    = round(r, 4)
            q_result[f"hit@{k}"]       = h
            q_result[f"rr"]            = round(rr, 4)

            aggregates[k]["precision"].append(p)
            aggregates[k]["recall"].append(r)
            aggregates[k]["hit"].append(h)
            aggregates[k]["rr"].append(rr)

        per_question.append(q_result)

    # Compute averages
    summary: Dict[str, Any] = {}
    for k in ks:
        vals = aggregates[k]
        summary[f"precision@{k}"] = round(float(np.mean(vals["precision"])), 4)
        summary[f"recall@{k}"]    = round(float(np.mean(vals["recall"])), 4)
        summary[f"hit@{k}"]       = round(float(np.mean(vals["hit"])), 4)
    summary["mrr"] = round(float(np.mean(aggregates[ks[0]]["rr"])), 4)

    return {
        "summary":      summary,
        "per_question": per_question,
    }


def load_evaluation_questions(csv_path: str) -> List[Dict[str, Any]]:
    """Load evaluation questions from a CSV file."""
    questions = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(dict(row))
    return questions


def save_results_csv(results: List[Dict[str, Any]], output_path: str) -> None:
    """Save per-question results to a CSV file."""
    if not results:
        return
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to: {output_path}")
