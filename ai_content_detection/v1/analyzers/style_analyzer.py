"""
Style uniformity analyzer.
Detects consistent writing style patterns typical of AI.
"""

from typing import Dict, Any

import numpy as np

from .base_analyzer import BaseAnalyzer
from ..core.logger import get_logger
from ..utils.text_utils import (
    get_sentences,
    calculate_average_word_length,
    calculate_sentence_lengths,
)

logger = get_logger(__name__)


class StyleAnalyzer(BaseAnalyzer):
    """Writing style and uniformity analysis."""

    def __init__(self):
        """Initialize style analyzer."""
        super().__init__("style")

    def _analyze_word_length_consistency(self, text: str) -> float:
        """Analyze consistency of word lengths."""
        words = text.split()
        if len(words) < 10:
            return 0.5

        word_lengths = [len(w) for w in words]
        mean_length = np.mean(word_lengths)
        std_length = np.std(word_lengths)

        # Coefficient of variation
        cv = std_length / max(mean_length, 1)

        # AI tends to have consistent word lengths (low CV)
        # Humans are more varied (high CV)

        if cv < 0.3:
            return 0.8  # Very consistent → AI-like
        elif cv < 0.5:
            return 0.6
        elif cv < 0.8:
            return 0.4
        else:
            return 0.2  # Highly varied → human-like

    def _analyze_sentence_length_consistency(self, text: str) -> float:
        """Analyze consistency of sentence lengths."""
        sentences = get_sentences(text)
        if len(sentences) < 3:
            return 0.5

        lengths = calculate_sentence_lengths(text)
        if len(lengths) < 3:
            return 0.5

        mean_length = np.mean(lengths)
        std_length = np.std(lengths)

        cv = std_length / max(mean_length, 1)

        # Similar to word length
        if cv < 0.3:
            return 0.8
        elif cv < 0.5:
            return 0.6
        elif cv < 0.8:
            return 0.4
        else:
            return 0.2

    def _analyze_punctuation_style(self, text: str) -> float:
        """Analyze punctuation usage patterns."""
        import re

        sentences = get_sentences(text)
        if not sentences:
            return 0.5

        punct_patterns = []
        for sentence in sentences:
            # Find all punctuation
            puncts = re.findall(r"[.!?;:,]", sentence)
            punct_patterns.append(len(puncts))

        if not punct_patterns:
            return 0.5

        # Consistency of punctuation
        mean_punct = np.mean(punct_patterns)
        std_punct = np.std(punct_patterns)

        cv = std_punct / max(mean_punct, 0.1)

        if cv < 0.4:
            return 0.7  # Consistent → AI-like
        elif cv < 0.8:
            return 0.5
        else:
            return 0.3

    def _analyze_paragraph_structure(self, text: str) -> float:
        """Analyze paragraph structure consistency."""
        import re

        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) < 2:
            return 0.5

        para_lengths = [len(p.split()) for p in paragraphs]
        mean_length = np.mean(para_lengths)
        std_length = np.std(para_lengths)

        cv = std_length / max(mean_length, 1)

        if cv < 0.3:
            return 0.8  # Consistent paragraphs → AI-like
        elif cv < 0.6:
            return 0.5
        else:
            return 0.3

    def _analyze_transition_words(self, text: str) -> float:
        """Analyze use of transition words."""
        import re

        TRANSITION_WORDS = {
            "however", "therefore", "thus", "hence",
            "moreover", "furthermore", "additionally",
            "meanwhile", "in conclusion", "in summary",
            "on the other hand", "first", "second", "third",
            "finally", "in addition", "for example",
        }

        text_lower = text.lower()
        transition_count = sum(
            len(re.findall(r"\b" + word + r"\b", text_lower))
            for word in TRANSITION_WORDS
        )

        word_count = len(text.split())
        transition_density = transition_count / max(word_count, 1)

        # AI uses more transition words
        if transition_density > 0.02:
            return 0.8
        elif transition_density > 0.01:
            return 0.6
        elif transition_density > 0.005:
            return 0.4
        else:
            return 0.2

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze writing style."""

        word_consistency = self._analyze_word_length_consistency(text)
        sentence_consistency = self._analyze_sentence_length_consistency(text)
        punctuation = self._analyze_punctuation_style(text)
        paragraph = self._analyze_paragraph_structure(text)
        transitions = self._analyze_transition_words(text)

        # AI tends to have: consistent style, proper transitions, structured paragraphs
        ai_score = (
            0.25 * word_consistency +
            0.25 * sentence_consistency +
            0.15 * punctuation +
            0.20 * paragraph +
            0.15 * transitions
        )

        confidence = max(
            abs(word_consistency - 0.5),
            abs(sentence_consistency - 0.5),
        ) + 0.15

        return self._create_result(
            score=ai_score,
            confidence=min(confidence, 0.9),
            details={
                "word_consistency": word_consistency,
                "sentence_consistency": sentence_consistency,
                "punctuation_style": punctuation,
                "paragraph_structure": paragraph,
                "transition_words": transitions,
            },
        )
