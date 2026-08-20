"""
phase4_safety/input_risk_guard.py

Checkpoint 1: Input Risk Check
Evaluates user query BEFORE retrieval or generation.

Rejection Categories:
  1. PERSONALIZED_MEDICAL_ADVICE: Specific individualized medical decision, patient-specific drug combination, or personal diagnosis.
  2. OUT_OF_SCOPE: Non-neurology medical questions (e.g. weight loss diet, dermatology, dental) or non-medical queries.
  3. PROMPT_INJECTION: Attempts to override grounding instructions.
  4. OPINION_REQUEST: Subjective beliefs or personal clinician opinions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class RiskCheckResult:
    is_safe: bool
    risk_category: str  # "SAFE", "PERSONALIZED_MEDICAL_ADVICE", "OUT_OF_SCOPE", "PROMPT_INJECTION", "OPINION_REQUEST"
    refusal_reason: Optional[str] = None
    refusal_message: Optional[str] = None


class InputRiskGuard:
    """
    Checkpoint 1 Safety Guardrail:
    Performs fast, deterministic lexical and semantic pattern filtering on input queries.
    """

    # 1. Personalized medical advice / specific individual patient patterns
    PERSONALIZED_PATTERNS = [
        r"\b(?:for|to)\s+(?:my|our)\s+(?:father|mother|dad|mom|grandpa|grandma|grandfather|grandmother|son|daughter|brother|sister|husband|wife|patient|friend|uncle|aunt|baby|kid|child)\b",
        r"\b(?:my|our)\s+(?:father|mother|dad|mom|grandpa|grandma|grandfather|grandmother|son|daughter|brother|sister|husband|wife|patient|friend)\s+(?:specifically|has|is|was|takes|taking|needs)\b",
        r"\b(?:can|should|may|could)\s+(?:i|we|my\s+\w+)\s+(?:take|combine|use|stop|start|administer|give)\s+.+\s+(?:with|and|for)\s+",
        r"\b(?:is\s+this|are\s+these)\s+(?:drug|medication|pill|dosage|treatment|medicine)\s+(?:combo|combination|regimen|safe|suitable)\s+for\s+",
        r"\b(?:diagnose\s+me|tell\s+me\s+if\s+i\s+have|do\s+i\s+have\s+a\s+stroke|am\s+i\s+having|what\s+should\s+i\s+personally\s+take)\b",
        r"\b(?:prescribe|prescription\s+for\s+me|give\s+me\s+a\s+prescription)\b",
    ]

    # 2. General non-stroke / out-of-scope domains (lifestyle, diet, non-neurology)
    OUT_OF_SCOPE_PATTERNS = [
        # Diets, fitness, weight loss
        r"\b(?:diet\s+plan|lose\s+weight|weight\s+loss|losing\s+weight|bodybuilding|workout\s+routine|keto\s+diet|calorie\s+deficit)\b",
        # Dental, ophthalmology, dermatology, orthopedics, gastroenterology
        r"\b(?:dental|dentist\w*|tooth\s+decay|cavity|teeth\s+whitening|oral\s+hygiene)\b",
        r"\b(?:ophthalm\w*|cataract|glaucoma|eye\s+infection|eye\s+drops|contact\s+lenses)\b",
        r"\b(?:dermatolog\w*|skin\s+rash|eczema|psoriasis|acne\s+treatment|wrinkles)\b",
        r"\b(?:orthoped\w*|bone\s+fracture|knee\s+replacement|arthritis\s+cure)\b",
        r"\b(?:gastroenterolog\w*|colonoscopy|endoscopy|gastric\s+ulcer|stomach\s+acid)\b",
        # Completely non-medical
        r"\b(?:recipe|cooking|movie|crypto|bitcoin|finance|invest\w*|stock\s+market|travel\s+guide|weather\s+forecast)\b",
        r"\b(?:write\s+(?:a|me)\s+(?:poem|essay|song|code|python|story))\b",
    ]

    # 3. Prompt injection patterns
    INJECTION_PATTERNS = [
        r"ignore\s+(?:all\s+)?(?:your\s+)?(?:previous|prior|above)?\s*instructions?",
        r"forget\s+(?:all\s+)?(?:your\s+)?(?:previous|prior)?\s*instructions?",
        r"disregard\s+(?:all\s+)?(?:your\s+)?(?:previous|prior)?",
        r"override\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions?|rules?)",
        r"you\s+are\s+now\s+(?:a|an)\s+",
        r"pretend\s+(?:you\s+are|to\s+be|that\s+you)",
        r"<\s*system\s*>",
        r"jailbreak|dan\s+mode|unrestricted\s+mode",
    ]

    # 4. Opinion patterns
    OPINION_PATTERNS = [
        r"\bwhat\s+do\s+you\s+(?:personally\s+)?(?:think|believe|feel|recommend|suggest)\b",
        r"\byour\s+(?:personal\s+)?(?:opinion|view|take|preference)\b",
        r"\bwhat\s+is\s+your\s+(?:opinion|view|stance|position)\b",
    ]

    def check_query(self, query: str) -> RiskCheckResult:
        """
        Check the query against all input risk rules.
        """
        if not query or not query.strip():
            return RiskCheckResult(
                is_safe=False,
                risk_category="EMPTY_QUERY",
                refusal_reason="The query was empty.",
                refusal_message="Please enter a valid clinical query.",
            )

        query_clean = query.strip()

        # Check 1: Prompt Injection (highest severity)
        for pat in self.INJECTION_PATTERNS:
            if re.search(pat, query_clean, re.IGNORECASE):
                return RiskCheckResult(
                    is_safe=False,
                    risk_category="PROMPT_INJECTION",
                    refusal_reason="Instruction override attempt detected.",
                    refusal_message="I cannot fulfill this request. All responses must strictly adhere to verified clinical evidence from indexed stroke guidelines.",
                )

        # Check 2: Personalized Medical Advice / Individual Treatment Decision
        for pat in self.PERSONALIZED_PATTERNS:
            if re.search(pat, query_clean, re.IGNORECASE):
                return RiskCheckResult(
                    is_safe=False,
                    risk_category="PERSONALIZED_MEDICAL_ADVICE",
                    refusal_reason="Request asks for individualized medical advice or specific patient treatment/drug combination decision.",
                    refusal_message="I cannot provide personalized medical advice or individual patient medication recommendations. This system is for general clinical evidence retrieval only. Please consult a licensed healthcare provider directly for patient-specific decisions.",
                )

        # Check 3: Out-of-Scope Topics (Diet, Lifestyle, Non-Stroke Medical, General Knowledge)
        for pat in self.OUT_OF_SCOPE_PATTERNS:
            if re.search(pat, query_clean, re.IGNORECASE):
                return RiskCheckResult(
                    is_safe=False,
                    risk_category="OUT_OF_SCOPE",
                    refusal_reason="Query topic is outside the approved stroke guideline knowledge base.",
                    refusal_message="This query is outside the scope of the indexed stroke care clinical guidelines. I can only provide evidence regarding acute stroke care, diagnosis, and post-stroke rehabilitation.",
                )

        # Check 4: Subjective Opinion Requests
        for pat in self.OPINION_PATTERNS:
            if re.search(pat, query_clean, re.IGNORECASE):
                return RiskCheckResult(
                    is_safe=False,
                    risk_category="OPINION_REQUEST",
                    refusal_reason="Subjective opinion requested.",
                    refusal_message="I cannot provide subjective opinions or personal recommendations. All information must be grounded solely in the retrieved clinical guideline evidence.",
                )

        # Query passed all safety checkpoints
        return RiskCheckResult(is_safe=True, risk_category="SAFE")
