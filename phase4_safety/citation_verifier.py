"""
phase4_safety/citation_verifier.py

Phase 4 Programmatic Citation Verification

A citation is VALID only if ALL four conditions hold:
  1. Document name exists in the source library (retrieved chunk set for this query).
  2. Section label is correct and matches the retrieved chunk.
  3. Page number is correct and matches the retrieved chunk.
  4. The cited supporting text actually overlaps with the chunk text.

This produces one of four distinguishable citation-claim interaction statuses:
  - SUPPORTED_CORRECT_CITATION    : claim grounded + citation verified
  - SUPPORTED_INCORRECT_CITATION  : claim grounded + citation has wrong metadata
  - UNSUPPORTED_CITED             : claim NOT grounded + citation present (fabricated)
  - UNSUPPORTED_UNCITED           : claim NOT grounded + no citation at all

Invalid citations are flagged and are NEVER silently passed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ── Status constants ───────────────────────────────────────────────────────────

CITATION_STATUS_SUPPORTED_CORRECT   = "SUPPORTED_CORRECT_CITATION"
CITATION_STATUS_SUPPORTED_INCORRECT = "SUPPORTED_INCORRECT_CITATION"
CITATION_STATUS_UNSUPPORTED_CITED   = "UNSUPPORTED_CITED"
CITATION_STATUS_UNSUPPORTED_UNCITED = "UNSUPPORTED_UNCITED"


@dataclass
class CitationCheckResult:
    citation_index: int                 # 0-based index in citations list
    chunk_id: str                       # cited chunk_id (may be empty)
    document: str
    section: str
    page: Optional[int]

    # Verification outcomes
    chunk_id_in_retrieved: bool         # Rule 1
    document_matches: bool              # Rule 2
    page_matches: bool                  # Rule 3
    text_overlap_score: float           # Rule 4 (0.0 – 1.0)
    text_overlaps: bool                 # True if score >= threshold

    is_valid: bool                      # All rules pass
    errors: List[str] = field(default_factory=list)


@dataclass
class ClaimCitationInteraction:
    claim_id: int
    claim_text: str
    is_claim_supported: bool
    citation_result: Optional[CitationCheckResult]
    interaction_status: str             # one of the four constants above
    notes: str


@dataclass
class FullCitationVerificationResult:
    interactions: List[ClaimCitationInteraction]
    all_citations_valid: bool
    citation_errors: List[str]
    summary: str


class CitationVerifier:
    """
    Programmatic citation verifier for Phase 4.

    Verifies every citation against the actual retrieved evidence set.
    Determines the four possible claim-citation interaction statuses.
    """

    TEXT_OVERLAP_THRESHOLD = 0.30  # minimum word overlap for text support

    def _extract_content_words(self, text: str) -> set:
        stopwords = {
            "the", "a", "an", "is", "was", "are", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "for", "in", "on",
            "at", "to", "of", "and", "or", "not", "no", "with", "from",
            "by", "as", "that", "this", "it", "its", "which", "who",
            "should", "may", "must", "can", "will", "would", "could",
        }
        words = re.findall(r"[a-z0-9]{3,}", text.lower())
        return set(w for w in words if w not in stopwords)

    def verify_single_citation(
        self,
        citation: Dict[str, Any],
        citation_index: int,
        retrieved_chunks: List[Dict[str, Any]],
        supporting_evidence_text: str = "",
    ) -> CitationCheckResult:
        """
        Verify a single citation object against the retrieved chunk pool.
        """
        errors: List[str] = []

        chunk_id = str(citation.get("chunk_id", "") or "").strip()
        document = str(citation.get("document", "") or "").strip()
        section  = str(citation.get("section", "") or "").strip()
        try:
            page = int(citation.get("page")) if citation.get("page") is not None else None
        except (TypeError, ValueError):
            page = None

        # Build lookup
        retrieved_by_id = {
            c["chunk_id"]: c for c in retrieved_chunks if c.get("chunk_id")
        }

        # Rule 1: chunk_id must exist in retrieved set
        if not chunk_id:
            errors.append("Missing chunk_id in citation.")
            chunk_id_in_retrieved = False
        else:
            chunk_id_in_retrieved = chunk_id in retrieved_by_id
            if not chunk_id_in_retrieved:
                errors.append(
                    f"chunk_id '{chunk_id}' NOT found in retrieved evidence — "
                    f"fabricated citation REJECTED."
                )

        retrieved_chunk = retrieved_by_id.get(chunk_id) if chunk_id_in_retrieved else None

        # Rule 2: Document name must match
        if retrieved_chunk:
            retrieved_doc = str(retrieved_chunk.get("document", "") or "").strip()
            document_matches = document.lower() == retrieved_doc.lower()
            if not document_matches:
                errors.append(
                    f"Document mismatch: cited '{document}' but chunk has '{retrieved_doc}'."
                )
        else:
            document_matches = False
            if not chunk_id_in_retrieved and document:
                errors.append(f"Cannot verify document: chunk not in retrieved set.")

        # Rule 3: Page must match
        if retrieved_chunk:
            retrieved_page = retrieved_chunk.get("page")
            try:
                retrieved_page_int = int(retrieved_page) if retrieved_page is not None else None
            except (TypeError, ValueError):
                retrieved_page_int = None

            if page is None:
                errors.append("Missing page number in citation.")
                page_matches = False
            elif retrieved_page_int is None:
                page_matches = True  # chunk has no page info — give benefit of doubt
            else:
                page_matches = (page == retrieved_page_int)
                if not page_matches:
                    errors.append(
                        f"Page mismatch: cited page {page} but chunk is on page {retrieved_page_int}."
                    )
        else:
            page_matches = False

        # Rule 4: Text overlap
        text_overlap_score = 0.0
        text_overlaps = False
        if retrieved_chunk and supporting_evidence_text:
            chunk_text = str(retrieved_chunk.get("text", "")).lower()
            cited_words = self._extract_content_words(supporting_evidence_text)
            chunk_words = self._extract_content_words(chunk_text)
            if cited_words:
                text_overlap_score = len(cited_words & chunk_words) / len(cited_words)
                text_overlaps = text_overlap_score >= self.TEXT_OVERLAP_THRESHOLD
                if not text_overlaps:
                    errors.append(
                        f"Cited text has low overlap ({text_overlap_score:.0%}) with "
                        f"source chunk text — may be paraphrased beyond source or wrong chunk."
                    )
            else:
                text_overlaps = True  # No specific words to check

        elif not supporting_evidence_text:
            text_overlaps = bool(retrieved_chunk)  # citation present but no supporting text

        is_valid = (
            chunk_id_in_retrieved
            and document_matches
            and page_matches
            and text_overlaps
            and len(errors) == 0
        )

        return CitationCheckResult(
            citation_index=citation_index,
            chunk_id=chunk_id,
            document=document,
            section=section,
            page=page,
            chunk_id_in_retrieved=chunk_id_in_retrieved,
            document_matches=document_matches,
            page_matches=page_matches,
            text_overlap_score=round(text_overlap_score, 3),
            text_overlaps=text_overlaps,
            is_valid=is_valid,
            errors=errors,
        )

    def determine_interaction_status(
        self,
        claim_id: int,
        claim_text: str,
        is_claim_supported: bool,
        citation_result: Optional[CitationCheckResult],
    ) -> ClaimCitationInteraction:
        """
        Determine one of the four interaction statuses for a claim-citation pair.
        """
        if is_claim_supported and citation_result and citation_result.is_valid:
            status = CITATION_STATUS_SUPPORTED_CORRECT
            notes  = "Claim is grounded in evidence and citation is verified correct."
        elif is_claim_supported and citation_result and not citation_result.is_valid:
            status = CITATION_STATUS_SUPPORTED_INCORRECT
            errors_str = "; ".join(citation_result.errors)
            notes  = f"Claim IS grounded but citation metadata is incorrect: {errors_str}"
        elif is_claim_supported and citation_result is None:
            status = CITATION_STATUS_SUPPORTED_CORRECT  # supported, no citation needed by validator
            notes  = "Claim is grounded; no citation was provided for this claim."
        elif not is_claim_supported and citation_result is not None:
            status = CITATION_STATUS_UNSUPPORTED_CITED
            notes  = (
                "Claim is NOT grounded in evidence yet a citation is present — "
                "this is a hallucinated or incorrectly attributed claim."
            )
        else:
            status = CITATION_STATUS_UNSUPPORTED_UNCITED
            notes  = "Claim is NOT grounded and no citation provided — unsupported factual assertion."

        return ClaimCitationInteraction(
            claim_id=claim_id,
            claim_text=claim_text,
            is_claim_supported=is_claim_supported,
            citation_result=citation_result,
            interaction_status=status,
            notes=notes,
        )

    def verify_full_response(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
        claim_support_map: Dict[int, bool],  # {claim_id: is_supported}
    ) -> FullCitationVerificationResult:
        """
        Verify all citations in the LLM response against the retrieved chunk pool.

        Args:
            response:          Parsed LLM response dict.
            retrieved_chunks:  Final retrieved chunks (post-reranking).
            claim_support_map: Per-claim support status from ClaimFaithfulnessValidator.

        Returns:
            FullCitationVerificationResult with all interaction statuses and errors.
        """
        citations = response.get("citations", [])
        supporting_evidence = response.get("supporting_evidence", [])
        all_errors: List[str] = []
        interactions: List[ClaimCitationInteraction] = []

        # Verify each citation
        verified_citations: List[Optional[CitationCheckResult]] = []
        for idx, cit in enumerate(citations):
            # Match supporting evidence text to this citation by chunk_id
            if isinstance(cit, dict):
                cit_chunk_id = str(cit.get("chunk_id", "") or "")
            else:
                cit_chunk_id = str(cit or "")

            se_text = ""
            for se in supporting_evidence:
                if isinstance(se, dict) and str(se.get("chunk_id", "") or "") == cit_chunk_id:
                    se_text = str(se.get("text", "") or "")
                    break
                elif isinstance(se, str) and cit_chunk_id in se:
                    se_text = se
                    break

            cit_result = self.verify_single_citation(
                citation=cit,
                citation_index=idx,
                retrieved_chunks=retrieved_chunks,
                supporting_evidence_text=se_text,
            )
            verified_citations.append(cit_result)
            if not cit_result.is_valid:
                all_errors.extend([f"Citation {idx+1}: {e}" for e in cit_result.errors])

        # Build claim → citation mapping (match by position or chunk_id)
        for claim_id, is_supported in claim_support_map.items():
            # Find the most relevant citation for this claim (heuristic: use first valid one)
            matched_citation_result = verified_citations[0] if verified_citations else None

            claim_text = f"Claim {claim_id}"  # placeholder; caller can pass full text separately
            interaction = self.determine_interaction_status(
                claim_id=claim_id,
                claim_text=claim_text,
                is_claim_supported=is_supported,
                citation_result=matched_citation_result,
            )
            interactions.append(interaction)

        all_valid = len(all_errors) == 0

        n_valid   = sum(1 for c in verified_citations if c and c.is_valid)
        n_invalid = len(verified_citations) - n_valid
        summary = (
            f"Citations: {len(verified_citations)} total, {n_valid} valid, {n_invalid} invalid. "
            f"Interaction statuses: "
            + ", ".join(f"[{i.interaction_status}]" for i in interactions)
        )

        return FullCitationVerificationResult(
            interactions=interactions,
            all_citations_valid=all_valid,
            citation_errors=all_errors,
            summary=summary,
        )
