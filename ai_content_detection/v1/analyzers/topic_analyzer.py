"""
Topic repetition analyzer.
Detects repetitive topic/keyword patterns typical of AI text.
"""

from collections import Counter
from typing import Dict, Any

import numpy as np

from .base_analyzer import BaseAnalyzer
from ..core.logger import get_logger
from ..utils.text_utils import (
    get_alpha_words,
    get_sentences,
    find_repeated_words,
)

logger = get_logger(__name__)


class TopicAnalyzer(BaseAnalyzer):
    """Topic repetition and keyword analysis."""

    # Common stopwords to exclude
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were",
        "in", "on", "of", "to", "and", "or", "for",
        "it", "its", "this", "that", "with", "by", "from",
        "be", "have", "has", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "must",
        "can", "as", "at", "be", "but", "if", "not", "no",
    }

    def __init__(self):
        """Initialize topic analyzer."""
        super().__init__("topic")

    def _analyze_keyword_concentration(self, text: str) -> float:
        """Analyze how concentrated keywords are."""
        words = get_alpha_words(text)
        if not words:
            return 0.5

        content_words = [
            w for w in words
            if w not in self.STOPWORDS and len(w) > 3
        ]

        if not content_words:
            return 0.5

        freq = Counter(content_words)
        top_freq = freq.most_common(1)[0][1]

        # AI tends to use keywords more repetitively
        repetition_rate = top_freq / len(content_words)

        # High repetition → likely AI
        if repetition_rate > 0.15:
            return 0.8
        elif repetition_rate > 0.10:
            return 0.7
        elif repetition_rate > 0.05:
            return 0.5
        else:
            return 0.3

    def _analyze_synonym_usage(self, text: str) -> float:
        """Analyze use of synonyms vs repetition."""
        # AI tends to use more diverse vocabulary
        # Humans often repeat the same words

        words = get_alpha_words(text)
        if len(words) < 10:
            return 0.5

        unique_words = len(set(words))
        vocab_richness = unique_words / len(words)

        # Rich vocabulary (0.5+) suggests AI
        # Limited vocabulary (<0.3) suggests human

        if vocab_richness > 0.6:
            return 0.3  # Diverse vocabulary, more human-like
        elif vocab_richness > 0.4:
            return 0.5
        else:
            return 0.8  # Repetitive vocabulary, more AI-like

    def _analyze_topic_consistency(self, text: str) -> float:
        """Analyze topic consistency across sentences."""
        sentences = get_sentences(text)
        if len(sentences) < 3:
            return 0.5

        # Extract keywords from each sentence
        sentence_keywords = []
        for sentence in sentences[:10]:  # Analyze first 10 sentences
            words = set(get_alpha_words(sentence))
            content = words - self.STOPWORDS
            if content:
                sentence_keywords.append(content)

        if not sentence_keywords:
            return 0.5

        # Calculate topic overlap between consecutive sentences
        overlaps = []
        for i in range(len(sentence_keywords) - 1):
            intersection = len(sentence_keywords[i] & sentence_keywords[i + 1])
            union = len(sentence_keywords[i] | sentence_keywords[i + 1])
            overlap = intersection / max(union, 1)
            overlaps.append(overlap)

        if not overlaps:
            return 0.5

        avg_overlap = np.mean(overlaps)

        # High overlap → consistent topic → AI-like
        if avg_overlap > 0.4:
            return 0.7
        elif avg_overlap > 0.2:
            return 0.5
        else:
            return 0.3

    def _analyze_term_clusters(self, text: str) -> float:
        """Analyze if keywords cluster together or spread out."""
        words = get_alpha_words(text)
        if len(words) < 20:
            return 0.5

        content_words = [
            w for w in words
            if w not in self.STOPWORDS and len(w) > 3
        ]

        if not content_words:
            return 0.5

        freq = Counter(content_words)
        top_words = [w for w, _ in freq.most_common(5)]

        # Find positions of top words
        positions = {}
        for w in top_words:
            positions[w] = [i for i, word in enumerate(words) if word == w]

        # Calculate spread
        if not positions:
            return 0.5

        spreads = []
        for word_positions in positions.values():
            if len(word_positions) > 1:
                spread = max(word_positions) - min(word_positions)
                spreads.append(spread / len(words))

        if not spreads:
            return 0.5

        avg_spread = np.mean(spreads)

        # Keywords that are clustered → AI-like (0.3 spread)
        # Keywords that are dispersed → human-like (0.8 spread)

        if avg_spread < 0.3:
            return 0.7
        elif avg_spread > 0.7:
            return 0.3
        else:
            return 0.5

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze topic patterns."""

        concentration = self._analyze_keyword_concentration(text)
        synonyms = self._analyze_synonym_usage(text)
        consistency = self._analyze_topic_consistency(text)
        clustering = self._analyze_term_clusters(text)

        # AI tends to: high concentration, lower synonym usage, high consistency, clustered terms
        ai_score = (
            0.30 * concentration +
            0.25 * (1.0 - synonyms) +  # Invert: AI has lower synonym diversity
            0.25 * consistency +
            0.20 * clustering
        )

        confidence = max(
            abs(concentration - 0.5),
            abs(consistency - 0.5),
        ) + 0.15

        return self._create_result(
            score=ai_score,
            confidence=min(confidence, 0.9),
            details={
                "keyword_concentration": concentration,
                "synonym_usage": synonyms,
                "topic_consistency": consistency,
                "term_clustering": clustering,
            },
        )
