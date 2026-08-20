"""
run_pipeline.py — CLI entry point for the Stroke RAG Phase 3 pipeline.

Usage:
    python run_pipeline.py "What is the time window for IV thrombolysis?"
    python run_pipeline.py --query "What is the time window for IV thrombolysis?"
    python run_pipeline.py --interactive

Output:
    Pretty-printed structured JSON response with evidence, citations,
    and Evidence Status.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)


def print_response(response: dict, verbose: bool = False):
    """Pretty-print the pipeline response."""
    print("\n" + "="*70)
    print("STROKE RAG — EVIDENCE-GROUNDED RESPONSE")
    print("="*70)

    ev_status = response.get("evidence_status", "Unknown")
    safety    = response.get("safety_status", "")
    summary   = response.get("clinical_summary", "")
    rec       = response.get("recommendation", "")

    print(f"Evidence Status: {ev_status}")
    print(f"Safety Status:   {safety}")

    if "Insufficient Evidence" in str(ev_status) or "Refused" in str(safety):
        print("\n[REFUSAL] Insufficient evidence / unsafe query.")
        print("   The indexed guidelines do not contain sufficient information or query is out of scope.")
        print("   Please consult a qualified clinician directly.")
        return

    if summary:
        print(f"\nClinical Summary:\n  {summary}")

    if rec:
        print(f"\nRecommendation:\n  {rec}")

    evidence = response.get("supporting_evidence", [])
    if evidence:
        print(f"\nSupporting Evidence ({len(evidence)} passage(s)):")
        for i, e in enumerate(evidence, 1):
            print(f"  [{i}] {e.get('document', '?')} | {e.get('section', '?')} | p.{e.get('page', '?')}")
            print(f"      {str(e.get('text', ''))[:200]}...")

    citations = response.get("citations", [])
    if citations:
        print(f"\nCitations:")
        for cit in citations:
            doc   = cit.get("document", "?")
            sec   = cit.get("section", "?")
            pg    = cit.get("page", "?")
            cid   = cit.get("chunk_id", "?")
            print(f"  [{doc}, {sec}, Page {pg}, chunk: {cid}]")

    if verbose:
        print("\n--- Retrieved Evidence (pre-generation) ---")
        for chunk in response.get("_retrieved_evidence", []):
            print(
                f"  Rank {chunk['rank']}: {chunk['chunk_id']} | "
                f"dist={chunk.get('cosine_distance', 'N/A')} | "
                f"reranker={chunk.get('reranker_score', 'N/A')}"
            )
        stats = response.get("_retrieval_stats", {})
        if stats:
            print(f"\n  Retrieval stats: {stats}")
        print("\n--- Validation Report ---")
        vr = response.get("_validation_report", {})
        print(json.dumps(vr, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Stroke RAG Phase 3 — Evidence-Grounded Clinical Query"
    )
    parser.add_argument("query", nargs="?", help="Clinical query")
    parser.add_argument("--query", "-q", dest="query_opt", help="Clinical query (alt flag)")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Run in interactive mode")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show retrieved evidence and validation details")
    parser.add_argument("--json", action="store_true",
                        help="Output raw JSON (for scripting)")
    parser.add_argument("--no-reranker", action="store_true",
                        help="Disable reranker (dense+BM25 only)")
    parser.add_argument("--pool", type=int, default=20,
                        help="Candidate pool size (default: 20)")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Final top-K chunks (default: 3)")
    args = parser.parse_args()

    # Build pipeline (loading model — may take 30–60s on first run)
    print("Initialising Stroke RAG Pipeline (loading models)…")
    from pipeline import StrokeRAGPipeline
    pipeline = StrokeRAGPipeline(
        candidate_pool=args.pool,
        final_top_k=args.top_k,
        use_reranker=not args.no_reranker,
    )
    print("Pipeline ready.\n")

    query = args.query or args.query_opt

    if args.interactive or not query:
        print("Stroke RAG Interactive Mode (type 'exit' to quit)")
        print("-"*50)
        while True:
            try:
                q = input("\nQuery: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
            if not q or q.lower() in ("exit", "quit", "q"):
                break
            response = pipeline.process_query(q)
            if args.json:
                # Strip private keys for clean output
                clean = {k: v for k, v in response.items() if not k.startswith("_")}
                print(json.dumps(clean, indent=2, ensure_ascii=False))
            else:
                print_response(response, verbose=args.verbose)
    else:
        response = pipeline.process_query(query)
        if args.json:
            clean = {k: v for k, v in response.items() if not k.startswith("_")}
            print(json.dumps(clean, indent=2, ensure_ascii=False))
        else:
            print_response(response, verbose=args.verbose)


if __name__ == "__main__":
    main()
