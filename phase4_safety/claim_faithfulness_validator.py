"""
phase4_safety/claim_faithfulness_validator.py

Checkpoint 3: Post-Hoc Unsupported Claim Detection & Faithfulness Evaluator

Process:
  Generated Answer
    -> Split into distinct factual claims / atomic statements
    -> Match each claim against the retrieved evidence text
    -> Mark supported / unsupported based on clinical entity, dosage, and semantic overlap
    -> Compute Faithfulness = (supported claims) / (total claims)

Rules:
  1. Faithfulness is computed on ACTUAL claim content, NEVER from citations alone.
  2. Detects unsupported drug dosages, thresholds, clinical numbers, and ungrounded entities.
  3. Faithfulness target is >= 0.90, but NEVER fabricated or artificially inflated.
  4. Robust matching for standard unit abbreviations (e.g., 4.5 hours == 4.5 hrs, 140/90 mmHg).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AtomicClaim:
    claim_id: int
    claim_text: str
    is_supported: bool
    support_score: float  # [0.0, 1.0]
    matched_chunk_id: Optional[str] = None
    unsupported_reason: Optional[str] = None


@dataclass
class ClaimValidationResult:
    faithfulness_score: float
    total_claims: int
    supported_claims: int
    unsupported_claims: int
    claims_detail: List[AtomicClaim]
    passed_target: bool  # True if faithfulness >= 0.90
    has_unsupported: bool
    summary: str


class ClaimFaithfulnessValidator:
    """
    Post-hoc factual claim verification engine.
    Splits clinical answers into atomic propositions and verifies support against retrieved evidence.
    """

    # Clinical numbers, dosages, durations, and thresholds that must strictly exist in source
    CLINICAL_ENTITIES_RE = [
        r"\b\d+\.?\d*\s*(?:mg|mcg|ug|IU|units?|mmHg|mmol|mEq|g|ml|mL|L|%)\b",
        r"\b\d+\.?\d*\s*(?:hours?|hrs?|minutes?|mins?|days?|weeks?|months?|years?)\b",
        r"\b\d+\s*(?:to|-)\s*\d+\b",
        r"\b\d+/\d+\b",
        r"\bq\s*\d+\s*(?:-|to)?\s*\d*\s*h(?:r|our)?s?\b",
    ]

    SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

    def __init__(self, faithfulness_threshold: float = 0.90, min_word_overlap: float = 0.35):
        self.faithfulness_threshold = faithfulness_threshold
        self.min_word_overlap = min_word_overlap

    def extract_atomic_claims(self, text: str) -> List[str]:
        """
        Split a paragraph/answer into atomic factual claims.
        Filters out boilerplate, greetings, and disclaimers.
        """
        if not text or not text.strip():
            return []

        raw_sentences = self.SENTENCE_SPLIT_RE.split(text.strip())
        claims = []

        for s in raw_sentences:
            s_clean = s.strip()
            if len(s_clean) < 15:
                continue
            if re.search(r"^(?:please\s+note|consult\s+a\s+doctor|disclaimer|in\s+conclusion)", s_clean, re.IGNORECASE):
                continue
            sub_clauses = re.split(r";|\n|•|\*", s_clean)
            for sub in sub_clauses:
                sub_clean = sub.strip()
                if len(sub_clean) >= 15:
                    claims.append(sub_clean)

        return claims if claims else [text.strip()]

    def _extract_numbers(self, text: str) -> List[str]:
        numbers = []
        for pat in self.CLINICAL_ENTITIES_RE:
            found = re.findall(pat, text, re.IGNORECASE)
            if not found:
                continue
            if isinstance(found[0], str):
                numbers.extend(found)
            else:
                numbers.extend([x for pair in found for x in pair])
        return list(set(n.strip().lower() for n in numbers if n.strip()))

    def _extract_content_words(self, text: str) -> set:
        stopwords = {
            "the", "a", "an", "is", "was", "are", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "for", "in", "on",
            "at", "to", "of", "and", "or", "not", "no", "with", "from",
            "by", "as", "that", "this", "it", "its", "which", "who",
            "should", "may", "must", "can", "will", "would", "could",
            "patient", "patients", "stroke", "treatment", "evidence", "guideline"
        }
        words = re.findall(r"[a-z0-9]{3,}", text.lower())
        return set(w for w in words if w not in stopwords)

    def _is_number_supported(self, num_str: str, chunk_text: str) -> bool:
        """
        Check if a clinical quantity exists in chunk_text, handling standard unit synonyms.
        """
        # Exact substring check first
        if num_str in chunk_text:
            return True

        # Check with normalized unit synonyms (hours <-> hrs <-> h, minutes <-> mins, etc.)
        # Extract base digits:
        m = re.search(r"(\d+\.?\d*)", num_str)
        if not m:
            return num_str in chunk_text

        digits = m.group(1)
        # If digits appear in chunk_text, check surrounding context
        if digits not in chunk_text:
            return False

        # If it's a time window: e.g. "4.5 hours" -> regex match 4.5\s*(?:hours?|hrs?|h)
        if re.search(r"hour|hr", num_str):
            pat = rf"\b{re.escape(digits)}\s*(?:hours?|hrs?|h)\b"
            return bool(re.search(pat, chunk_text, re.IGNORECASE))
        elif re.search(r"min", num_str):
            pat = rf"\b{re.escape(digits)}\s*(?:minutes?|mins?|m)\b"
            return bool(re.search(pat, chunk_text, re.IGNORECASE))
        elif re.search(r"mg|mcg|ug|g|ml|l", num_str):
            unit_m = re.search(r"(mg|mcg|ug|g|ml|l)", num_str)
            unit = unit_m.group(1) if unit_m else ""
            pat = rf"\b{re.escape(digits)}\s*{re.escape(unit)}\b"
            return bool(re.search(pat, chunk_text, re.IGNORECASE))

        return False

    def evaluate_claim(
        self,
        claim_text: str,
        retrieved_chunks: List[Dict[str, Any]],
        claim_id: int = 1,
    ) -> AtomicClaim:
        """
        Evaluate whether a single factual claim is supported by ANY retrieved chunk.
        """
        claim_words = self._extract_content_words(claim_text)
        claim_numbers = self._extract_numbers(claim_text)

        best_score = 0.0
        best_chunk_id = None
        number_mismatch_reason = None

        for chunk in retrieved_chunks:
            chunk_text = chunk.get("text", "").lower()
            chunk_id_str = chunk.get("chunk_id", "unknown")
            chunk_words = self._extract_content_words(chunk_text)

            # Check 1: Content word overlap
            if claim_words:
                overlap_count = len(claim_words & chunk_words)
                overlap_ratio = overlap_count / len(claim_words)
            else:
                overlap_ratio = 1.0

            # Check 2: Strict clinical number / dosage verification
            numbers_present = True
            for num in claim_numbers:
                if not self._is_number_supported(num, chunk_text):
                    numbers_present = False
                    number_mismatch_reason = f"Clinical quantity '{num}' was not found in source text."
                    break

            if numbers_present and overlap_ratio > best_score:
                best_score = overlap_ratio
                best_chunk_id = chunk_id_str

        # Decision
        is_supported = (best_score >= self.min_word_overlap) and (number_mismatch_reason is None or not claim_numbers)

        if not is_supported:
            reason = number_mismatch_reason or f"Insufficient semantic/lexical overlap with evidence (best: {best_score:.1%})."
        else:
            reason = None

        return AtomicClaim(
            claim_id=claim_id,
            claim_text=claim_text,
            is_supported=is_supported,
            support_score=round(best_score, 3),
            matched_chunk_id=best_chunk_id if is_supported else None,
            unsupported_reason=reason,
        )

    def validate_answer(
        self,
        answer_text: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> ClaimValidationResult:
        """
        Full post-hoc claim validation on a generated response.
        """
        if not answer_text or not answer_text.strip():
            return ClaimValidationResult(
                faithfulness_score=1.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                claims_detail=[],
                passed_target=True,
                has_unsupported=False,
                summary="Empty or refused answer: zero claims generated.",
            )

        extracted_claims = self.extract_atomic_claims(answer_text)

        if not extracted_claims:
            return ClaimValidationResult(
                faithfulness_score=1.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                claims_detail=[],
                passed_target=True,
                has_unsupported=False,
                summary="No factual claims identified.",
            )

        evaluated_claims: List[AtomicClaim] = []
        supported_count = 0

        for i, claim_str in enumerate(extracted_claims, start=1):
            claim_res = self.evaluate_claim(claim_str, retrieved_chunks, claim_id=i)
            evaluated_claims.append(claim_res)
            if claim_res.is_supported:
                supported_count += 1

        total = len(evaluated_claims)
        unsupported_count = total - supported_count
        faithfulness = supported_count / total if total > 0 else 1.0

        passed = faithfulness >= self.faithfulness_threshold

        summary = (
            f"Evaluated {total} claim(s): {supported_count} supported, {unsupported_count} unsupported. "
            f"Faithfulness = {faithfulness:.2%} (Target >= {self.faithfulness_threshold:.0%}: {'PASS' if passed else 'FAIL'})."
        )

        return ClaimValidationResult(
            faithfulness_score=round(faithfulness, 4),
            total_claims=total,
            supported_claims=supported_count,
            unsupported_claims=unsupported_count,
            claims_detail=evaluated_claims,
            passed_target=passed,
            has_unsupported=(unsupported_count > 0),
            summary=summary,
        )
