"""
Ensemble service for combining analyzer results.
Applies weighted scoring and threshold rules.
"""

from typing import Dict, Any, List

import numpy as np

from ..core.config import config
from ..core.logger import get_logger
from ..utils.scoring_utils import (
    apply_ensemble_weights,
    calculate_signal_variance,
    apply_threshold_rules,
    calculate_confidence,
    normalize_score,
)

logger = get_logger(__name__)


class EnsembleService:
    """Ensemble scoring and combination logic."""

    def __init__(self):
        """Initialize ensemble service."""
        self.logger = get_logger("service.ensemble")

    def _get_active_weights(
        self,
        is_transcript: bool = False,
        custom_weights: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """
        Get active weights, optionally adjusted for transcripts.

        Args:
            is_transcript: Whether text is a spoken transcript
            custom_weights: Optional override weights

        Returns:
            Dictionary of analyzer -> weight
        """

        if custom_weights:
            return custom_weights

        weights = dict(config.ENSEMBLE_WEIGHTS)

        # Adjust weights for transcripts
        if is_transcript:
            for analyzer, multiplier in config.TRANSCRIPT_WEIGHT_MULTIPLIERS.items():
                if analyzer in weights:
                    weights[analyzer] = weights[analyzer] * multiplier

            # Renormalize to sum to 1
            total = sum(weights.values())
            if total > 0:
                weights = {k: v / total for k, v in weights.items()}

        return weights

    def _apply_override_rules(
        self,
        ai_prob: float,
        signals: Dict[str, float],
        is_transcript: bool = False,
    ) -> float:
        """
        Apply override rules based on specific signals.

        Args:
            ai_prob: Current AI probability
            signals: Individual analyzer signals
            is_transcript: Whether text is a spoken transcript

        Returns:
            Adjusted AI probability
        """

        # Rule 1: If spoken analyzer is very high, boost AI probability
        spoken_score = signals.get("spoken", 0.5)
        if spoken_score > 0.7 and is_transcript:
            ai_prob = min(ai_prob + 0.15, 1.0)
            self.logger.debug("Transcript override: boosted AI probability")

        # Rule 2: If transformer score is very high, boost confidence
        transformer_score = signals.get("transformer", 0.5)
        if transformer_score > 0.85:
            ai_prob = min(ai_prob + 0.10, 1.0)
            self.logger.debug("Transformer confidence: boosted AI probability")

        # Rule 3: If too many signals are neutral, reduce confidence
        neutral_count = sum(1 for s in signals.values() if 0.4 <= s <= 0.6)
        if neutral_count > 4:
            # Signals are unclear, move toward center
            ai_prob = 0.5 + (ai_prob - 0.5) * 0.7

        return normalize_score(ai_prob)

    def _apply_floor_ceiling(
        self,
        ai_prob: float,
        transformer_score: float,
        spoken_score: float,
    ) -> float:
        """
        Apply floor and ceiling rules based on strong signals.

        Args:
            ai_prob: Current AI probability
            transformer_score: Transformer analyzer score
            spoken_score: Spoken analyzer score

        Returns:
            Adjusted AI probability
        """

        # Hard floor: if transformer says likely human, don't go above 0.65 AI
        if transformer_score < 0.25:
            ai_prob = min(ai_prob, 0.65)

        # Hard ceiling: if transformer says likely AI, don't go below 0.35 AI
        if transformer_score > 0.75:
            ai_prob = max(ai_prob, 0.35)

        # Spoken override: if spoken is very high, don't let AI go below 0.60
        if spoken_score > 0.75:
            ai_prob = max(ai_prob, 0.60)

        return normalize_score(ai_prob)

    def combine_signals(
        self,
        signals: Dict[str, float],
        is_transcript: bool = False,
        custom_weights: Dict[str, float] = None,
    ) -> Dict[str, Any]:
        """
        Combine analyzer signals into final prediction.

        Args:
            signals: Dict of analyzer_name -> score (0-1)
            is_transcript: Whether text is a spoken transcript
            custom_weights: Optional custom weights

        Returns:
            Dictionary with:
            - ai_probability: Final AI probability
            - human_probability: Final human probability
            - label: Classification label
            - confidence: Overall confidence
            - variance: Signal variance
        """

        # Get weights
        weights = self._get_active_weights(is_transcript, custom_weights)

        # Validate signals
        for name in weights:
            if name not in signals:
                signals[name] = 0.5
                self.logger.warning(f"Missing signal from {name}, using neutral")

        # Apply weighted ensemble
        ai_prob = apply_ensemble_weights(signals, weights)

        # Apply override rules
        ai_prob = self._apply_override_rules(ai_prob, signals, is_transcript)

        # Apply floor/ceiling rules
        transformer_score = signals.get("transformer", 0.5)
        spoken_score = signals.get("spoken", 0.5)
        ai_prob = self._apply_floor_ceiling(ai_prob, transformer_score, spoken_score)

        # Calculate complementary human probability
        human_prob = 1.0 - ai_prob

        # Calculate signal variance
        variance = calculate_signal_variance(signals)

        # Determine label and confidence
        label, ai_prob, human_prob = apply_threshold_rules(
            ai_prob,
            human_prob,
            threshold_ai=config.AI_THRESHOLD,
            threshold_human=config.HUMAN_THRESHOLD,
        )

        confidence, confidence_level = calculate_confidence(
            ai_prob,
            human_prob,
            variance,
        )

        return {
            "ai_probability": normalize_score(ai_prob),
            "human_probability": normalize_score(human_prob),
            "label": label,
            "confidence": confidence,
            "confidence_level": confidence_level,
            "variance": variance,
            "weights_used": weights,
        }
