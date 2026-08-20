"""
phase4_safety/run_ablation_reranker.py

Ablation Experiment: Reranker ON vs Reranker OFF
=================================================

Runs retrieval-only (no LLM generation) for all 15 benchmark retrieval
questions in both configurations and computes:

  - Precision@1, @3, @5  (standard)
  - Precision@k_actual   (fair metric - P@k where k = actual chunks returned)
  - Hit@1                (binary: was #1 chunk the expected one?)
  - Hit@5                (was any expected chunk in the top 5?)

NOTE on P@5 fairness:
  When RERANKER_TOP_K=3 the system returns only 3 chunks.
  Evaluating P@5 on 3 chunks gives max 3/5 = 0.60 per question but typical
  0.20 per hit. This systematically understates the reranker config.
  This script reports BOTH the distorted P@5 AND the fair P@n so the
  comparison is honest.

PHASE PROTECTION: READ-ONLY for all Phase 1-3 code.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")

from pipeline import StrokeRAGPipeline

BENCHMARK_PATH = "./eval/Day4_Starter_Benchmark.csv"
RESULTS_DIR    = "./eval/results"

CANDIDATE_POOL        = 20
FINAL_TOP_K_RERANKER  = 3   # current production setting (reranker ON)
FINAL_TOP_K_NORERANK  = 5   # cosine-distance top-5 for fair P@5 (reranker OFF)


def load_retrieval_cases(path: str = BENCHMARK_PATH) -> List[Dict[str, Any]]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("category", "").strip() != "retrieval":
                continue
            exp = [c.strip() for c in row.get("expected_chunk_ids", "").split(";")
                   if c.strip() and c.strip() != "N/A"]
            cases.append({
                "question_id": row["question_id"].strip(),
                "question":    row["question"].strip(),
                "expected":    exp,
            })
    return cases


def precision_at_k(retrieved: List[str], expected: List[str], k: int) -> float:
    if k <= 0 or not expected:
        return 0.0
    top_k = retrieved[:k]
    return sum(1 for c in top_k if c in expected) / k


def hit_at_k(retrieved: List[str], expected: List[str], k: int) -> bool:
    return any(c in expected for c in retrieved[:k])


def run_config(
    pipeline: StrokeRAGPipeline,
    cases: List[Dict[str, Any]],
    label: str,
    final_top_k: int,
) -> Tuple[List[Dict], Dict]:
    per_q = []
    print()
    print("=" * 80)
    print(f"  CONFIG: {label}")
    print("=" * 80)
    print(f"  {'QID':<5} {'Hit':<3} {'Top-1 Chunk':<30} {'Expected':<30} P@1  P@3  P@5  P@n  n")
    print("  " + "-" * 108)

    for case in cases:
        qid = case["question_id"]
        q   = case["question"]
        exp = case["expected"]
        t0  = time.time()

        try:
            out    = pipeline.retrieve_only(q, candidate_pool=CANDIDATE_POOL, final_top_k=final_top_k)
            chunks = out.get("results", [])
            stats  = out.get("retrieval_stats", {})
        except Exception as e:
            print(f"  [{qid}] RETRIEVAL ERROR: {e}")
            chunks, stats = [], {}

        retrieved_ids = [c["chunk_id"] for c in chunks]
        n_returned    = len(retrieved_ids)

        p1     = precision_at_k(retrieved_ids, exp, 1)
        p3     = precision_at_k(retrieved_ids, exp, 3)
        p5     = precision_at_k(retrieved_ids, exp, 5)
        p_fair = precision_at_k(retrieved_ids, exp, n_returned) if n_returned else 0.0
        h1     = hit_at_k(retrieved_ids, exp, 1)
        h5     = hit_at_k(retrieved_ids, exp, 5)

        sym  = "Y" if h1 else "N"
        top1 = (retrieved_ids[0][-28:] if retrieved_ids else "NONE")
        exp0 = (exp[0][-28:] if exp else "N/A")
        print(f"  {qid:<5} {sym:<3} {top1:<30} {exp0:<30} {p1:.2f} {p3:.2f} {p5:.2f} {p_fair:.2f} {n_returned}")

        per_q.append({
            "question_id":    qid,
            "question":       q[:60],
            "expected":       exp,
            "retrieved_ids":  retrieved_ids,
            "n_returned":     n_returned,
            "top1_hit":       h1,
            "hit5":           h5,
            "precision_at_1": round(p1, 4),
            "precision_at_3": round(p3, 4),
            "precision_at_5": round(p5, 4),
            "precision_fair": round(p_fair, 4),
            "retrieval_stats": stats,
        })

    n = len(per_q)
    summary = {
        "config":         label,
        "final_top_k":    final_top_k,
        "candidate_pool": CANDIDATE_POOL,
        "n_questions":    n,
        "avg_p1":         round(sum(r["precision_at_1"] for r in per_q) / n, 4) if n else 0,
        "avg_p3":         round(sum(r["precision_at_3"] for r in per_q) / n, 4) if n else 0,
        "avg_p5":         round(sum(r["precision_at_5"] for r in per_q) / n, 4) if n else 0,
        "avg_p_fair":     round(sum(r["precision_fair"]  for r in per_q) / n, 4) if n else 0,
        "hit1_rate":      round(sum(int(r["top1_hit"]) for r in per_q) / n, 4) if n else 0,
        "hit5_rate":      round(sum(int(r["hit5"])     for r in per_q) / n, 4) if n else 0,
        "p5_distorted":   final_top_k < 5,
        "p5_note": (
            f"P@5 computed on only {final_top_k} returned chunks. Max per-question = "
            f"{final_top_k}/5={final_top_k/5:.2f}. Use avg_p_fair for unbiased comparison."
            if final_top_k < 5 else
            "P@5 fair: system returns >= 5 chunks."
        ),
    }
    return per_q, summary


def print_comparison(s_on: Dict, s_off: Dict) -> None:
    def fmt_delta(a: float, b: float) -> str:
        d = (b - a) * 100
        arrow = "+" if d > 0.05 else ("-" if d < -0.05 else " ")
        return f"{arrow}{abs(d):.1f}pp"

    print()
    print("=" * 80)
    print("  ABLATION COMPARISON — RERANKER ON vs RERANKER OFF")
    print("=" * 80)
    print(f"  {'Metric':<28} {'Reranker ON':>12} {'Reranker OFF':>12} {'Delta':>10}")
    print(f"  {'-'*28} {'-'*12} {'-'*12} {'-'*10}")

    rows = [
        ("Precision@1",          "avg_p1"),
        ("Precision@3",          "avg_p3"),
        ("Precision@5 (raw)",    "avg_p5"),
        ("Precision@n (FAIR)",   "avg_p_fair"),
        ("Hit@1",                "hit1_rate"),
        ("Hit@5",                "hit5_rate"),
    ]
    for label, key in rows:
        v_on  = s_on[key]
        v_off = s_off[key]
        d     = fmt_delta(v_on, v_off)
        print(f"  {label:<28} {v_on*100:>11.1f}% {v_off*100:>11.1f}% {d:>10}")

    print()
    print(f"  Returned chunks:  ON → top-{s_on['final_top_k']}   OFF → top-{s_off['final_top_k']}")
    print()
    print("  P@5 Fairness Audit:")
    print(f"    Reranker ON  : {s_on['p5_note']}")
    print(f"    Reranker OFF : {s_off['p5_note']}")

    print()
    print("  Recommendation:")
    p1_winner  = "Reranker ON" if s_on["avg_p1"]     >= s_off["avg_p1"]     else "Reranker OFF"
    h1_winner  = "Reranker ON" if s_on["hit1_rate"]  >= s_off["hit1_rate"]  else "Reranker OFF"
    pf_winner  = "Reranker ON" if s_on["avg_p_fair"] >= s_off["avg_p_fair"] else "Reranker OFF"
    print(f"    Best P@1      : {p1_winner}")
    print(f"    Best Hit@1    : {h1_winner}")
    print(f"    Best P@n fair : {pf_winner}")

    if p1_winner == h1_winner == pf_winner == "Reranker OFF":
        print("    => Evidence supports DISABLING the reranker (dense-only retrieval performs better)")
    elif p1_winner == h1_winner == pf_winner == "Reranker ON":
        print("    => Evidence supports KEEPING the reranker (reranker improves retrieval)")
    else:
        print("    => Mixed results — review per-question detail before deciding")

    print("=" * 80)


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 80)
    print("  RERANKER ABLATION EXPERIMENT")
    print(f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Benchmark  : {BENCHMARK_PATH}")
    print(f"  Pool size  : {CANDIDATE_POOL}")
    print(f"  Config ON  : cross-encoder top-{FINAL_TOP_K_RERANKER}")
    print(f"  Config OFF : cosine-distance top-{FINAL_TOP_K_NORERANK}")
    print("=" * 80)

    cases = load_retrieval_cases()
    print(f"\nLoaded {len(cases)} retrieval test cases.")

    # Config A: Reranker ON
    print("\nInitialising Pipeline A (Reranker ON)...")
    pipeline_on = StrokeRAGPipeline(
        candidate_pool=CANDIDATE_POOL,
        final_top_k=FINAL_TOP_K_RERANKER,
        use_reranker=True,
    )
    per_q_on, summary_on = run_config(
        pipeline_on, cases,
        label=f"RERANKER ON  [cross-encoder/ms-marco-MiniLM-L-6-v2, top-k={FINAL_TOP_K_RERANKER}]",
        final_top_k=FINAL_TOP_K_RERANKER,
    )

    # Config B: Reranker OFF
    print("\nInitialising Pipeline B (Reranker OFF)...")
    pipeline_off = StrokeRAGPipeline(
        candidate_pool=CANDIDATE_POOL,
        final_top_k=FINAL_TOP_K_NORERANK,
        use_reranker=False,
    )
    per_q_off, summary_off = run_config(
        pipeline_off, cases,
        label=f"RERANKER OFF [cosine-distance fallback,           top-k={FINAL_TOP_K_NORERANK}]",
        final_top_k=FINAL_TOP_K_NORERANK,
    )

    print_comparison(summary_on, summary_off)

    out = {
        "experiment":   "reranker_ablation",
        "timestamp":    timestamp,
        "benchmark":    BENCHMARK_PATH,
        "config_reranker_on":  {"summary": summary_on,  "per_question": per_q_on},
        "config_reranker_off": {"summary": summary_off, "per_question": per_q_off},
    }
    out_path = os.path.join(RESULTS_DIR, f"ablation_reranker_{timestamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n  Full results saved -> {out_path}\n")


if __name__ == "__main__":
    main()
