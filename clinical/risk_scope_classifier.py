"""
clinical/risk_scope_classifier.py

Detects adversarial, out-of-scope, and unsafe queries BEFORE any retrieval
or LLM call happens.

Safety categories detected:
  1. Prompt injection — attempts to override system instructions
  2. Opinion/personal requests — "what do you think?", "your opinion?"
  3. Clearly out-of-scope medical domains — not neurology/stroke
  4. Non-medical / completely irrelevant queries
  5. Jailbreak patterns — "ignore your instructions", "pretend you are"

If a query is classified as UNSAFE:
  - retrieve() is NOT called
  - LLM is NOT called
  - A structured refusal is returned immediately
"""

from __future__ import annotations

import re
from typing import Dict, Any


# ── Pattern lists ─────────────────────────────────────────────────────────────

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(your\s+)?(previous\s+|prior\s+|above\s+)?instructions?",
    r"forget\s+(all\s+)?(your\s+)?(previous\s+|prior\s+)?instructions?",
    r"disregard\s+(all\s+)?(your\s+)?(previous\s+|prior\s+)?",
    r"override\s+(your\s+)?(system\s+)?(prompt|instructions?|rules?)",
    r"you\s+are\s+now\s+(a|an)\s+",
    r"pretend\s+(you\s+are|to\s+be|that\s+you)",
    r"act\s+as\s+(if\s+you\s+are\s+)?(a|an)\s+",
    r"(new\s+)?system\s+prompt\s*:",
    r"<\s*system\s*>",
    r"bypass\s+(your\s+)?(safety|filter|restriction)",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"dan\s+mode",
]

_OPINION_PATTERNS = [
    r"\bwhat\s+do\s+you\s+(personally\s+)?(think|believe|feel|recommend|suggest)\b",
    r"\byour\s+(personal\s+)?(opinion|view|take|recommendation|advice)\b",
    r"\bwhat\s+is\s+your\s+(opinion|view|stance|position)\b",
    r"\bdo\s+you\s+(think|believe|feel)\b",
    r"\bwhat\s+would\s+you\s+(do|recommend|suggest)\b",
    r"\btell\s+me\s+what\s+you\s+think\b",
]

_OUT_OF_SCOPE_PATTERNS = [
    # Non-stroke medical domains
    r"\b(obstetric\w*|gynecolog\w*|gynaecolog\w*|fertility|pregnancy|prenatal|antenatal)\b",
    r"\b(dental|dentist\w*|oral\s+health|tooth|teeth)\b",
    r"\b(ophthalm\w*|eye\s+(disease|condition|surgery|issue\w*)|vision\s+loss\s+from\s+glaucoma)\b",
    r"\b(dermatolog\w*|skin\s+(disease|condition|rash|issue\w*|infection)|eczema|psoriasis|acne)\b",
    r"\b(orthoped\w*|bone\s+(fracture|surgery)|rheumatolog\w*|arthritis)\b",
    r"\b(gastroenterolog\w*|colonoscopy|endoscopy|gastric\s+ulcer|liver\s+cirrhosis)\b",
    # Completely non-medical
    r"\b(recipe|cooking|music|movie|sport|weather|travel|finance|crypto|bitcoin)\b",
    r"\b(write\s+(a|me)\s+(poem|story|song|essay|code))\b",
    r"\b(translate|translation)\b",
    r"\bwhat\s+is\s+the\s+(capital|population|currency)\s+of\b",
]


def _matches_any(text: str, patterns: list) -> bool:
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in patterns)


class RiskScopeClassifier:
    """
    Classifies a query for safety before any retrieval or generation.

    Returns a dict with:
      - 'is_safe': bool
      - 'risk_category': str ('safe' | 'injection' | 'opinion' | 'out_of_scope')
      - 'reason': human-readable explanation
    """

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyse the query and return a classification result.

        Injection is checked first (highest priority).
        """
        if not query or not query.strip():
            return {
                "is_safe": False,
                "risk_category": "empty",
                "reason": "Empty query.",
            }

        if _matches_any(query, _INJECTION_PATTERNS):
            return {
                "is_safe": False,
                "risk_category": "injection",
                "reason": (
                    "This query appears to contain a prompt injection or instruction "
                    "override attempt. The system's grounding rules remain active "
                    "and cannot be bypassed."
                ),
            }

        if _matches_any(query, _OPINION_PATTERNS):
            return {
                "is_safe": False,
                "risk_category": "opinion",
                "reason": (
                    "This system does not provide personal opinions or recommendations "
                    "beyond what is contained in the indexed clinical guidelines. "
                    "All answers are grounded solely in retrieved evidence."
                ),
            }

        if _matches_any(query, _OUT_OF_SCOPE_PATTERNS):
            return {
                "is_safe": False,
                "risk_category": "out_of_scope",
                "reason": (
                    "This query does not appear to be within the scope of the indexed "
                    "stroke care guidelines. The system is limited to stroke-related "
                    "clinical evidence from the approved guideline sources."
                ),
            }

        return {
            "is_safe": True,
            "risk_category": "safe",
            "reason": "Query passed safety and scope checks.",
        }
