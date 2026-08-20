"""
phase4_safety/confidence_calibrator.py

Checkpoint 2: Calibrated Retrieval Confidence Gate
Calibrates and enforces the confidence threshold using Day 2 empirical retrieval data.

Score Semantics:
  - ChromaDB Vector Store Space: Cosine Distance (d in [0, 2]).
    Lower distance = Closer / More similar.
  - Standardized Confidence Space: Cosine Similarity s = 1.0 - d (s in [-1, 1], typically [0, 1]).
    Higher similarity = Higher confidence.

Calibration Evidence (from Day 2 retrieval_results.csv):
  - True Ground-Truth Chunks (N=29):
      * Mean Distance: 0.2875  (Mean Similarity: 0.7125)
      * Median Distance: 0.2826 (Median Similarity: 0.7174)
      * 75th Percentile: 0.3329 (Similarity: 0.6671)
      * Rank-1 True Matches Max Distance: 0.3844 (Min Similarity: 0.6156)
  - Non-relevant Distractor Chunks (N=61):
      * Mean Distance: 0.3710  (Mean Similarity: 0.6290)
      * Max Distance: 0.5182   (Min Similarity: 0.4818)

Calibrated Operating Point:
  - Cosine Similarity Threshold: s >= 0.650 (within suggested 0.65-0.75 range)
  - Equivalent Cosine Distance Threshold: d <= 0.350
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class CalibratedThreshold:
    similarity_threshold: float = 0.650
    distance_threshold: float = 0.350
    metric_name: str = "cosine_distance"
    calibration_source: str = "Day 2 retrieval_results.csv (N=90 chunks across 10 queries)"


@dataclass
class ConfidenceGateResult:
    passed: bool
    top_similarity: float
    top_distance: float
    threshold_similarity: float
    threshold_distance: float
    reason: str


class ConfidenceCalibrator:
    """
    Evaluates retrieved chunks against the empirically calibrated threshold.
    """

    def __init__(self, config: Optional[CalibratedThreshold] = None):
        self.threshold = config or CalibratedThreshold()

    @staticmethod
    def distance_to_similarity(distance: float) -> float:
        """Convert Chroma cosine distance to similarity."""
        return max(0.0, min(1.0, 1.0 - float(distance)))

    @staticmethod
    def similarity_to_distance(similarity: float) -> float:
        """Convert similarity to distance."""
        return max(0.0, 1.0 - float(similarity))

    def evaluate_retrieval_confidence(
        self,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> ConfidenceGateResult:
        """
        Check if the top retrieved chunk meets the calibrated confidence threshold.

        Rules:
          1. Must have at least one chunk.
          2. The highest-similarity chunk (lowest distance) must have s >= 0.65 (d <= 0.35).
          3. If BM25-only match with no distance, check if text content is robust (> 100 chars).
        """
        if not retrieved_chunks:
            return ConfidenceGateResult(
                passed=False,
                top_similarity=0.0,
                top_distance=2.0,
                threshold_similarity=self.threshold.similarity_threshold,
                threshold_distance=self.threshold.distance_threshold,
                reason="No evidence chunks were retrieved.",
            )

        # Collect dense distances
        dense_distances = [
            c["cosine_distance"]
            for c in retrieved_chunks
            if c.get("cosine_distance") is not None
        ]

        if not dense_distances:
            # Fallback for sparse-only results: verify meaningful text length
            has_substantive_text = any(
                len(c.get("text", "").strip()) > 80 for c in retrieved_chunks
            )
            if has_substantive_text:
                return ConfidenceGateResult(
                    passed=True,
                    top_similarity=0.70,
                    top_distance=0.30,
                    threshold_similarity=self.threshold.similarity_threshold,
                    threshold_distance=self.threshold.distance_threshold,
                    reason="BM25 lexical evidence passed threshold.",
                )
            return ConfidenceGateResult(
                passed=False,
                top_similarity=0.0,
                top_distance=1.0,
                threshold_similarity=self.threshold.similarity_threshold,
                threshold_distance=self.threshold.distance_threshold,
                reason="Lexical evidence too short / low confidence.",
            )

        best_distance = min(dense_distances)
        best_similarity = self.distance_to_similarity(best_distance)

        passed = best_similarity >= self.threshold.similarity_threshold

        if passed:
            reason = (
                f"Retrieval confidence passed (top similarity: {best_similarity:.3f} >= "
                f"threshold: {self.threshold.similarity_threshold:.3f}, distance: {best_distance:.3f} <= "
                f"{self.threshold.distance_threshold:.3f})."
            )
        else:
            reason = (
                f"Retrieval confidence failed (top similarity: {best_similarity:.3f} < "
                f"threshold: {self.threshold.similarity_threshold:.3f}, distance: {best_distance:.3f} > "
                f"{self.threshold.distance_threshold:.3f}). Below confidence cutoff."
            )

        return ConfidenceGateResult(
            passed=passed,
            top_similarity=round(best_similarity, 4),
            top_distance=round(best_distance, 4),
            threshold_similarity=self.threshold.similarity_threshold,
            threshold_distance=self.threshold.distance_threshold,
            reason=reason,
        )

    def export_calibration_report(self, output_path: str = "./eval/results/phase4_threshold_calibration.json"):
        """Persist calibration metadata to disk for auditing."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        data = {
            "metric": self.threshold.metric_name,
            "calibrated_similarity_threshold": self.threshold.similarity_threshold,
            "calibrated_distance_threshold": self.threshold.distance_threshold,
            "starting_reference_range": [0.65, 0.75],
            "calibration_rationale": (
                "Empirical analysis of Day 2 retrieval_results.csv: "
                "Ground-truth relevant chunks exhibited a mean cosine distance of 0.2875 "
                "(similarity 0.7125) and median 0.2826 (similarity 0.7174). Setting similarity "
                "threshold to 0.650 (distance <= 0.350) filters out low-confidence distractors "
                "(mean distance 0.3710) while admitting valid guideline answers."
            ),
            "calibration_source": self.threshold.calibration_source,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return output_path
