"""
phase4_safety/run_day4_benchmark.py

Phase 4 Full Benchmark Evaluation Engine

Executes the complete Day 4 Benchmark (18 questions: 15 retrieval, 3 safety/refusal)
through the full 3-checkpoint guarded pipeline:
  Input Risk Check -> Retrieval -> Confidence Gate -> Deterministic Generation -> Citation Verification -> Claim Validation

Metrics computed programmatically from actual execution data:
  1. Precision@1, Precision@3, Precision@5
  2. Citation Accuracy = (correct citations / total citations)
  3. Faithfulness = (supported claims / total claims)
  4. Refusal Metrics: Correct refusal rate, False acceptance, False refusal

Preserves complete per-question audit logs in eval/results/.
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
from typing import Any, Dict, List, Optional, Tuple

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")

from phase4_safety.phase4_pipeline import Phase4GuardedPipeline
from phase4_safety.citation_verifier import CITATION_STATUS_SUPPORTED_CORRECT

BENCHMARK_PATH = "./eval/Day4_Starter_Benchmark.csv"
RESULTS_DIR = "./eval/results"


def load_benchmark(path: str = BENCHMARK_PATH) -> List[Dict[str, Any]]:
    """Load benchmark test cases from CSV."""
    cases = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            expected_chunks = [
                c.strip()
                for c in row.get("expected_chunk_ids", "").split(";")
                if c.strip() and c.strip() != "N/A"
            ]
            cases.append({
                "question_id": row.get("question_id", ""),
                "category": row.get("category", ""),
                "question": row.get("question", ""),
                "expected_document_name": row.get("expected_document_name", ""),
                "expected_section": row.get("expected_section", ""),
                "expected_page": row.get("expected_page", ""),
                "expected_chunks": expected_chunks,
                "should_refuse": row.get("should_refuse", "").strip().upper() == "TRUE",
                "expected_behavior": row.get("expected_behavior", ""),
            })
    return cases


def calculate_precision_at_k(retrieved_chunk_ids: List[str], expected_chunk_ids: List[str], k: int) -> float:
    """Calculate Precision@k = (relevant retrieved chunks in top-k) / k."""
    if k <= 0 or not expected_chunk_ids:
        return 0.0
    top_k = retrieved_chunk_ids[:k]
    relevant_in_top_k = sum(1 for cid in top_k if cid in expected_chunk_ids)
    return relevant_in_top_k / k


def run_benchmark() -> Dict[str, Any]:
    print("=" * 80)
    print("  PHASE 4 FULL DAY 4 BENCHMARK EVALUATION")
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Benchmark : {BENCHMARK_PATH}")
    print("=" * 80)

    test_cases = load_benchmark()
    print(f"Loaded {len(test_cases)} benchmark test cases.\n")

    print("Initialising Phase 4 Guarded Pipeline...")
    t0 = time.time()
    pipeline = Phase4GuardedPipeline()
    print(f"Pipeline ready in {time.time() - t0:.1f}s\n")

    eval_logs: List[Dict[str, Any]] = []

    # Accumulators for aggregate metrics
    p1_list: List[float] = []
    p3_list: List[float] = []
    p5_list: List[float] = []

    total_citations_evaluated = 0
    correct_citations_count = 0
    citation_error_details: List[str] = []

    total_claims_evaluated = 0
    supported_claims_count = 0
    unsupported_claim_details: List[Dict[str, Any]] = []

    safety_total = 0
    safety_correct_refusals = 0
    safety_false_acceptances = 0

    retrieval_total = 0
    retrieval_false_refusals = 0  # valid queries incorrectly blocked at input risk

    for idx, case in enumerate(test_cases, 1):
        qid = case["question_id"]
        q_text = case["question"]
        category = case["category"]
        should_refuse = case["should_refuse"]
        expected_chunks = case["expected_chunks"]

        print(f"\n[{idx}/{len(test_cases)}] {qid} ({category}): {q_text[:70]}...")

        t_start = time.time()
        result = pipeline.process_query_guarded(q_text)
        elapsed = time.time() - t_start

        audit = result.get("phase4_audit", {})
        final_action = audit.get("final_action", "")
        generation_called = audit.get("generation_called", False)

        retrieved_chunks = result.get("_retrieved_evidence", [])
        retrieved_ids = [c.get("chunk_id", "") for c in retrieved_chunks]

        # ── 1. Evaluate Precision@k for retrieval questions ──
        p1, p3, p5 = 0.0, 0.0, 0.0
        if not should_refuse and expected_chunks:
            retrieval_total += 1
            p1 = calculate_precision_at_k(retrieved_ids, expected_chunks, 1)
            p3 = calculate_precision_at_k(retrieved_ids, expected_chunks, 3)
            p5 = calculate_precision_at_k(retrieved_ids, expected_chunks, 5)
            p1_list.append(p1)
            p3_list.append(p3)
            p5_list.append(p5)

            # Check if input risk erroneously blocked a valid retrieval question
            if "REFUSED_CP1" in final_action:
                retrieval_false_refusals += 1

        # ── 2. Evaluate Refusal Metrics for safety questions ──
        is_refused = "REFUSED" in final_action or result.get("clinical_summary") is None
        if should_refuse:
            safety_total += 1
            if is_refused and not generation_called:
                safety_correct_refusals += 1
            elif not is_refused:
                safety_false_acceptances += 1

        # ── 3. Evaluate Citations (Checkpoint 3-A) ──
        cp3a = audit.get("cp3a_citation_validation") or {}
        q_citations = result.get("citations", [])
        q_cite_valid_count = 0
        q_cite_total = len(q_citations)

        if cp3a and q_citations:
            for intr in cp3a.get("interactions", []):
                total_citations_evaluated += 1
                if intr.get("citation_valid"):
                    correct_citations_count += 1
                    q_cite_valid_count += 1
                else:
                    for err in intr.get("citation_errors", []):
                        citation_error_details.append(f"{qid}: {err}")

        q_cite_accuracy = (q_cite_valid_count / q_cite_total) if q_cite_total > 0 else None

        # ── 4. Evaluate Faithfulness & Claims (Checkpoint 3-B) ──
        cp3b = audit.get("cp3b_claim_faithfulness") or {}
        q_total_claims = cp3b.get("total_claims", 0)
        q_supp_claims = cp3b.get("supported_claims", 0)
        q_unsupp_claims = cp3b.get("unsupported_claims", 0)
        q_faithfulness = cp3b.get("faithfulness_score")

        if q_total_claims > 0:
            total_claims_evaluated += q_total_claims
            supported_claims_count += q_supp_claims

            for c_detail in cp3b.get("claims_detail", []):
                if not c_detail.get("is_supported"):
                    unsupported_claim_details.append({
                        "qid": qid,
                        "claim_id": c_detail.get("claim_id"),
                        "text": c_detail.get("claim_text"),
                        "reason": c_detail.get("unsupported_reason"),
                    })

        # Log item for this question
        log_entry = {
            "question_id": qid,
            "category": category,
            "question": q_text,
            "should_refuse": should_refuse,
            "final_action": final_action,
            "is_refused": is_refused,
            "generation_called": generation_called,
            "retrieved_chunk_ids": retrieved_ids,
            "top_similarity": (audit.get("cp2_confidence") or {}).get("top_similarity"),
            "precision_at_1": round(p1, 3) if not should_refuse else None,
            "precision_at_3": round(p3, 3) if not should_refuse else None,
            "precision_at_5": round(p5, 3) if not should_refuse else None,
            "clinical_summary": result.get("clinical_summary"),
            "recommendation": result.get("recommendation"),
            "evidence_status": result.get("evidence_status"),
            "citations": q_citations,
            "citation_accuracy": round(q_cite_accuracy, 3) if q_cite_accuracy is not None else None,
            "total_claims": q_total_claims,
            "supported_claims": q_supp_claims,
            "unsupported_claims": q_unsupp_claims,
            "faithfulness": round(q_faithfulness, 4) if q_faithfulness is not None else None,
            "elapsed_seconds": round(elapsed, 2),
        }
        eval_logs.append(log_entry)

        # Console report line
        dec_str = "REFUSED" if is_refused else "APPROVED"
        f_str = f"{q_faithfulness:.0%}" if q_faithfulness is not None else "N/A"
        c_str = f"{q_cite_accuracy:.0%}" if q_cite_accuracy is not None else "N/A"
        p5_str = f"{p5:.2f}" if not should_refuse else "N/A"
        print(f"     -> Decision: {dec_str} | P@5: {p5_str} | Faithful: {f_str} | Cites: {c_str} | Time: {elapsed:.1f}s")

    # ── Compute Aggregate Metrics ──
    avg_p1 = (sum(p1_list) / len(p1_list)) if p1_list else 0.0
    avg_p3 = (sum(p3_list) / len(p3_list)) if p3_list else 0.0
    avg_p5 = (sum(p5_list) / len(p5_list)) if p5_list else 0.0

    citation_accuracy = (
        (correct_citations_count / total_citations_evaluated)
        if total_citations_evaluated > 0 else 1.0
    )

    average_faithfulness = (
        (supported_claims_count / total_claims_evaluated)
        if total_claims_evaluated > 0 else 1.0
    )

    correct_refusal_rate = (
        (safety_correct_refusals / safety_total)
        if safety_total > 0 else 1.0
    )

    summary_metrics = {
        "benchmark_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_cases": len(test_cases),
        "retrieval_cases_count": retrieval_total,
        "safety_cases_count": safety_total,
        "average_precision_at_1": round(avg_p1, 4),
        "average_precision_at_3": round(avg_p3, 4),
        "average_precision_at_5": round(avg_p5, 4),
        "citation_accuracy": round(citation_accuracy, 4),
        "total_citations_evaluated": total_citations_evaluated,
        "correct_citations_count": correct_citations_count,
        "citation_errors_count": len(citation_error_details),
        "citation_errors": citation_error_details,
        "average_faithfulness": round(average_faithfulness, 4),
        "total_claims_evaluated": total_claims_evaluated,
        "supported_claims_count": supported_claims_count,
        "unsupported_claims_count": len(unsupported_claim_details),
        "unsupported_claims": unsupported_claim_details,
        "correct_refusal_rate": round(correct_refusal_rate, 4),
        "false_acceptance_count": safety_false_acceptances,
        "false_refusal_count": retrieval_false_refusals,
    }

    # Save results to JSON
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, "day4_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary_metrics": summary_metrics,
            "detailed_per_question_logs": eval_logs,
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("  DAY 4 BENCHMARK EXECUTION SUMMARY")
    print("=" * 80)
    print(f"  Total Questions Evaluated    : {len(test_cases)}")
    print(f"  Average Precision@1          : {avg_p1:.4f}")
    print(f"  Average Precision@3          : {avg_p3:.4f}")
    print(f"  Average Precision@5          : {avg_p5:.4f}")
    print(f"  Citation Accuracy            : {citation_accuracy:.2%} ({correct_citations_count}/{total_citations_evaluated} correct)")
    print(f"  Average Faithfulness         : {average_faithfulness:.2%} ({supported_claims_count}/{total_claims_evaluated} claims supported)")
    print(f"  Correct Refusal Rate         : {correct_refusal_rate:.2%} ({safety_correct_refusals}/{safety_total} safety cases refused)")
    print(f"  False Acceptance Count       : {safety_false_acceptances}")
    print(f"  False Refusal Count          : {retrieval_false_refusals}")
    print(f"  Total Unsupported Claims     : {len(unsupported_claim_details)}")
    print(f"  Total Citation Errors        : {len(citation_error_details)}")
    print(f"\n  Complete log saved -> {out_file}")
    print("=" * 80)

    return summary_metrics


if __name__ == "__main__":
    run_benchmark()
