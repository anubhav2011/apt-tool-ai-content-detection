"""
Scoring utility functions.
"""

import numpy as np
from typing import Dict, Tuple


def normalize_score(score: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Normalize score to [0, 1] range."""
    return float(np.clip(score, 0.0, 1.0))


def calculate_confidence(
    ai_prob: float,
    human_prob: float,
    signal_variance: float = 0.0,
) -> Tuple[float, str]:
    """
    Calculate confidence level and category.

    Args:
        ai_prob: AI probability
        human_prob: Human probability
        signal_variance: Variance in analyzer signals

    Returns:
        Tuple of (confidence_score, confidence_level)
    """

    # Base confidence is the max probability
    base_confidence = max(ai_prob, human_prob)

    # Reduce confidence if signals are inconsistent
    variance_penalty = signal_variance * 0.2
    final_confidence = normalize_score(base_confidence - variance_penalty)

    # Determine confidence level
    if final_confidence >= 0.75:
        level = "high"
    elif final_confidence >= 0.50:
        level = "medium"
    else:
        level = "low"

    return final_confidence, level


def apply_ensemble_weights(
    signals: Dict[str, float],
    weights: Dict[str, float],
) -> float:
    """
    Apply weighted ensemble to signals.

    Args:
        signals: Dict of analyzer -> score
        weights: Dict of analyzer -> weight

    Returns:
        Weighted ensemble score
    """

    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.5

    weighted_score = sum(
        signals.get(analyzer, 0.5) * weight
        for analyzer, weight in weights.items()
    )

    return normalize_score(weighted_score / total_weight)


def calculate_signal_variance(signals: Dict[str, float]) -> float:
    """Calculate variance across analyzer signals."""
    if not signals:
        return 0.5

    values = list(signals.values())
    if len(values) < 2:
        return 0.0

    return float(np.std(values))


def apply_threshold_rules(
    ai_prob: float,
    human_prob: float,
    threshold_ai: float = 0.5,
    threshold_human: float = 0.45,
) -> Tuple[str, float, float]:
    """
    Apply threshold rules to determine label.

    Args:
        ai_prob: AI probability
        human_prob: Human probability
        threshold_ai: AI classification threshold
        threshold_human: Human classification threshold

    Returns:
        Tuple of (label, final_ai_prob, final_human_prob)
    """

    # Ensure probabilities sum to ~1.0
    total = ai_prob + human_prob
    if total > 0:
        ai_prob = ai_prob / total
        human_prob = human_prob / total

    if ai_prob >= threshold_ai:
        label = "Likely AI"
    elif human_prob >= threshold_human:
        label = "Likely Human"
    else:
        label = "Mixed/Uncertain"

    return label, ai_prob, human_prob
