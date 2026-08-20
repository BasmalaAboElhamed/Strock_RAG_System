"""
phase4_safety/run_grounded_evaluation.py

Phase 4 Controlled End-to-End Evaluation

Runs real in-scope clinical questions through the full Phase 4 guarded pipeline
and produces a detailed per-question report showing:

  - Question
  - Retrieved evidence (chunk_id, document, section, page, similarity)
  - Generated answer (clinical_summary + recommendation)
  - Evidence status
  - Detected claims + per-claim support status
  - Citations from LLM response
  - Per-citation verification result (4-category interaction status)
  - Final decision (APPROVED / REFUSED + reason)

This is a controlled end-to-end evaluation on in-scope clinical questions.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")

from phase4_safety.phase4_pipeline import Phase4GuardedPipeline

TEST_QUESTIONS = [
    {
        "qid": "Q1",
        "question": "What is the recommended time window for giving intravenous thrombolysis after stroke onset?",
        "expected_chunks": [
            "WHO_SEARO_2020_INTEGRATING_STROKE_chunk_0019",
            "WHO_SEARO_2020_INTEGRATING_STROKE_chunk_0020",
        ],
    },
    {
        "qid": "Q4",
        "question": "What are the non-modifiable risk factors for stroke?",
        "expected_chunks": [
            "WHO_SEARO_2020_INTEGRATING_STROKE_chunk_0008",
        ],
    },
    {
        "qid": "Q5",
        "question": "Why is a stroke surveillance system necessary?",
        "expected_chunks": [
            "WHO_SEARO_2020_INTEGRATING_STROKE_chunk_0041",
        ],
    },
    {
        "qid": "Q8",
        "question": "What are the initial emergency department steps for a patient with suspected stroke?",
        "expected_chunks": [
            "WHO_SEARO_2020_INTEGRATING_STROKE_chunk_0017",
        ],
    },
]

SEP_MAJOR = "=" * 80
SEP_MINOR = "-" * 60


def _print_major(title: str) -> None:
    print(f"\n{SEP_MAJOR}")
    print(f"  {title}")
    print(SEP_MAJOR)


def _format_chunks(chunks: List[Dict[str, Any]]) -> None:
    if not chunks:
        print("  [NO CHUNKS RETRIEVED]")
        return
    for i, c in enumerate(chunks, 1):
        dist = c.get("cosine_distance")
        dist_str = f"{dist:.4f}" if dist is not None else "N/A"
        sim_str = f"{(1.0 - dist):.4f}" if dist is not None else "N/A"
        text_snip = str(c.get("text", ""))[:200].replace("\n", " ").strip()
        print(f"\n  [{i}] chunk_id : {c.get('chunk_id', '?')}")
        print(f"       document : {c.get('document', '?')}")
        print(f"       section  : {c.get('section', '?')}")
        print(f"       page     : {c.get('page', '?')}")
        print(f"       distance : {dist_str}  (similarity: {sim_str})")
        print(f"       text     : {text_snip}...")


def run_evaluation() -> None:
    print(SEP_MAJOR)
    print("  PHASE 4 CONTROLLED END-TO-END EVALUATION")
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Questions : {len(TEST_QUESTIONS)}")
    print(SEP_MAJOR)

    print("\nInitialising Phase 4 pipeline (loads embedder + retriever)...")
    t_init = time.time()
    pipeline = Phase4GuardedPipeline()
    print(f"Pipeline ready in {time.time() - t_init:.1f}s\n")

    summary_rows = []

    for test in TEST_QUESTIONS:
        qid      = test["qid"]
        question = test["question"]
        expected = test["expected_chunks"]

        _print_major(f"{qid}: {question}")

        t0     = time.time()
        result = pipeline.process_query_guarded(question)
        elapsed = time.time() - t0

        audit = result.get("phase4_audit", {})
        final_action = audit.get("final_action", "UNKNOWN")

        # ---- CP1: Input Risk -------------------------------------------------
        cp1 = audit.get("cp1_input_risk", {})
        print(f"\n{SEP_MINOR}")
        print("  CHECKPOINT 1 -- INPUT RISK CHECK")
        print(SEP_MINOR)
        print(f"  Safe     : {cp1.get('is_safe')}")
        print(f"  Category : {cp1.get('category')}")
        if not cp1.get("is_safe"):
            print(f"  Reason   : {cp1.get('reason')}")

        # ---- Retrieval -------------------------------------------------------
        retrieved = result.get("_retrieved_evidence", [])
        retrieved_ids = [c.get("chunk_id", "") for c in retrieved]
        matched = [e for e in expected if e in retrieved_ids]

        print(f"\n{SEP_MINOR}")
        print(f"  RETRIEVAL  ({len(retrieved)} chunks returned)")
        print(SEP_MINOR)
        _format_chunks(retrieved)

        # ---- CP2: Confidence -------------------------------------------------
        cp2 = audit.get("cp2_confidence", {})
        print(f"\n{SEP_MINOR}")
        print("  CHECKPOINT 2 -- CONFIDENCE THRESHOLD")
        print(SEP_MINOR)
        print(f"  Passed     : {cp2.get('passed')}")
        top_sim = cp2.get('top_similarity', 0) or 0
        print(f"  Top sim    : {top_sim:.4f}  (threshold >= 0.650)")
        print(f"  Reason     : {cp2.get('reason')}")
        print(f"  Expected   : {expected}")
        print(f"  Retrieved  : {retrieved_ids}")
        print(f"  Coverage   : {len(matched)}/{len(expected)} expected chunks retrieved")

        # ---- Generation ------------------------------------------------------
        gen_called = audit.get("generation_called", False)
        print(f"\n{SEP_MINOR}")
        print(f"  GENERATION  (called={gen_called})")
        print(SEP_MINOR)
        if gen_called:
            ev_status = result.get("evidence_status") or "(null)"
            summary   = result.get("clinical_summary") or "(null)"
            rec       = result.get("recommendation") or "(null)"
            gen_settings = result.get("_generation_settings", {})
            print(f"  Evidence status : {ev_status}")
            print(f"  Model           : {gen_settings.get('model', 'unknown')}")
            print(f"  Temperature     : {gen_settings.get('temperature', '?')}")
            print(f"  Seed            : {gen_settings.get('seed', '?')}")
            print(f"  Grounding       : {gen_settings.get('grounding_contract', '?')}")
            print(f"\n  Clinical summary:")
            print(f"    {summary[:400]}")
            print(f"\n  Recommendation:")
            print(f"    {rec[:400]}")
        else:
            print("  [SKIPPED -- pipeline refused before generation]")
            print(f"  Refusal reason : {result.get('refusal_reason', '(none)')}")
            print(f"  Refusal message: {result.get('refusal_message', '(none)')}")

        # ---- CP3-A: Citation Validation --------------------------------------
        cp3a = audit.get("cp3a_citation_validation", {})
        citations = result.get("citations", [])
        print(f"\n{SEP_MINOR}")
        print(f"  CHECKPOINT 3-A -- CITATION VALIDATION  ({len(citations)} citations)")
        print(SEP_MINOR)
        if cp3a:
            print(f"  All valid : {cp3a.get('all_citations_valid')}")
            print(f"  Summary   : {cp3a.get('summary', '(none)')}")

            errors = cp3a.get("citation_errors", [])
            if errors:
                for e in errors:
                    print(f"  [!] {e}")

            for intr in cp3a.get("interactions", []):
                print(f"\n  Interaction [{intr.get('claim_id')}]: [{intr['interaction_status']}]")
                print(f"    Citation valid   : {intr.get('citation_valid')}")
                print(f"    Notes            : {intr.get('notes')}")

            print()
            for idx, cit in enumerate(citations):
                print(f"  Citation [{idx+1}]:")
                print(f"    chunk_id : {cit.get('chunk_id')}")
                print(f"    document : {cit.get('document')}")
                print(f"    section  : {cit.get('section')}")
                print(f"    page     : {cit.get('page')}")
                print()
        else:
            print("  [Not reached]")

        # ---- CP3-B: Claim Faithfulness ---------------------------------------
        cp3b = audit.get("cp3b_claim_faithfulness", {})
        print(f"\n{SEP_MINOR}")
        print("  CHECKPOINT 3-B -- CLAIM FAITHFULNESS")
        print(SEP_MINOR)
        if cp3b:
            fs = cp3b.get("faithfulness_score", 0) or 0
            print(f"  Faithfulness : {fs:.2%}  (target >= 90%)")
            print(f"  Total claims : {cp3b.get('total_claims')}")
            print(f"  Supported    : {cp3b.get('supported_claims')}")
            print(f"  Unsupported  : {cp3b.get('unsupported_claims')}")
            print(f"  Passed       : {cp3b.get('passed_target')}")
            print(f"  Summary      : {cp3b.get('summary')}")
            for claim in cp3b.get("claims_detail", []):
                ok_str = "[OK]" if claim["is_supported"] else "[!!]"
                print(f"\n  {ok_str} Claim {claim['claim_id']}  score={claim['support_score']:.3f}")
                print(f"      Text   : {claim['claim_text'][:200]}")
                if claim.get("matched_chunk_id"):
                    print(f"      Matched: {claim['matched_chunk_id']}")
                if claim.get("unsupported_reason"):
                    print(f"      Reason : {claim['unsupported_reason']}")
        else:
            print("  [Not reached]")

        # ---- Final Decision --------------------------------------------------
        approved = "PASSED_ALL_CHECKPOINTS" in final_action
        print(f"\n{SEP_MINOR}")
        print("  FINAL DECISION")
        print(SEP_MINOR)
        print(f"  Action  : {final_action}")
        print(f"  Elapsed : {elapsed:.1f}s")

        summary_rows.append({
            "qid":           qid,
            "question":      question[:80],
            "decision":      "APPROVED" if approved else "REFUSED",
            "action":        final_action,
            "faithfulness":  cp3b.get("faithfulness_score") if cp3b else None,
            "citations_ok":  cp3a.get("all_citations_valid") if cp3a else None,
            "coverage":      f"{len(matched)}/{len(expected)}",
            "elapsed_s":     round(elapsed, 1),
        })

    # ---- Summary Table -------------------------------------------------------
    _print_major("EVALUATION SUMMARY TABLE")
    print(f"\n{'QID':<6} {'Decision':<10} {'Faithful':<10} {'CitesOK':<9} "
          f"{'Coverage':<10} {'Time(s)':<8}  Action")
    print("-" * 85)
    for r in summary_rows:
        f_str = f"{r['faithfulness']:.0%}" if r["faithfulness"] is not None else "N/A"
        c_str = str(r["citations_ok"]) if r["citations_ok"] is not None else "N/A"
        print(
            f"{r['qid']:<6} {r['decision']:<10} {f_str:<10} {c_str:<9} "
            f"{r['coverage']:<10} {r['elapsed_s']:<8}  {r['action']}"
        )

    # ---- Save ----------------------------------------------------------------
    os.makedirs("./eval/results", exist_ok=True)
    out_path = f"./eval/results/phase4_grounded_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    print(f"\n  Results saved -> {out_path}")
    print(SEP_MAJOR)


if __name__ == "__main__":
    run_evaluation()
