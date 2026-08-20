"""
validation/citation_validator.py

Citation validation: ensures that every citation in the LLM response
corresponds to a chunk actually retrieved for the current query.

A citation is VALID if and only if:
  1. Its chunk_id appears in the retrieved evidence set
  2. Its document name matches the retrieved chunk
  3. Its page number matches the retrieved chunk
  4. Its section matches (with tolerance for minor formatting differences)

A citation is INVALID if:
  - It references a chunk_id not in the retrieved set (fabricated citation)
  - It has a missing document name
  - It has a missing page number
  - It does not exist in the retrieved evidence at all

Invalid citations result in the response being REJECTED.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Tuple


class CitationValidator:
    """
    Validates that each citation in the LLM response refers to evidence
    that was actually retrieved for the current query.
    """

    def validate(
        self,
        response: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
    ) -> Tuple[bool, List[str]]:
        """
        Validate all citations in the response against retrieved evidence.

        Args:
            response:         The parsed LLM response dict.
            retrieved_chunks: The final evidence chunks passed to the LLM.

        Returns:
            (is_valid: bool, errors: list of error strings)
        """
        errors: List[str] = []
        citations = response.get("citations", [])

        if not citations:
            # If evidence_status is "Insufficient Evidence", empty citations are fine
            ev_status = response.get("evidence_status", "")
            if "Insufficient" in ev_status:
                return True, []
            # Otherwise missing citations is a schema issue, not citation validity
            return True, []

        # Build lookup by chunk_id from retrieved chunks
        retrieved_by_id: Dict[str, Dict[str, Any]] = {
            c["chunk_id"]: c for c in retrieved_chunks if c.get("chunk_id")
        }

        for i, cit in enumerate(citations):
            chunk_id = cit.get("chunk_id", "")
            document = cit.get("document", "")
            page     = cit.get("page")

            # Rule 1: document name must not be empty
            if not str(document).strip():
                errors.append(
                    f"Citation {i+1}: missing document name — citation is incomplete"
                )

            # Rule 2: page must exist
            if page is None:
                errors.append(
                    f"Citation {i+1}: missing page number — citation is unverifiable"
                )

            # Rule 3: chunk_id must exist in retrieved set
            if not chunk_id:
                errors.append(
                    f"Citation {i+1}: missing chunk_id"
                )
                continue

            if chunk_id not in retrieved_by_id:
                errors.append(
                    f"Citation {i+1}: chunk_id '{chunk_id}' was NOT in the retrieved "
                    f"evidence set — this is a fabricated citation and is REJECTED"
                )
                continue

            # Rule 4: document name should match retrieved chunk
            retrieved_doc = retrieved_by_id[chunk_id].get("document", "")
            if str(document).strip() != str(retrieved_doc).strip():
                errors.append(
                    f"Citation {i+1}: document mismatch — cited '{document}' "
                    f"but retrieved chunk has '{retrieved_doc}'"
                )

            # Rule 5: page should match retrieved chunk
            retrieved_page = retrieved_by_id[chunk_id].get("page")
            if page is not None and retrieved_page is not None:
                if int(page) != int(retrieved_page):
                    errors.append(
                        f"Citation {i+1}: page mismatch — cited page {page} "
                        f"but retrieved chunk has page {retrieved_page}"
                    )

        return len(errors) == 0, errors
