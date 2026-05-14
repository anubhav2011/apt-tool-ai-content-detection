"""
Grammar and syntax analyzer.
Detects grammatical patterns typical of AI vs human text.
"""

import re
from typing import Dict, Any

from .base_analyzer import BaseAnalyzer
from ..core.logger import get_logger
from ..utils.text_utils import (
    get_sentences,
    count_punctuation,
    has_proper_capitalization,
)

logger = get_logger(__name__)


class GrammarAnalyzer(BaseAnalyzer):
    """Grammar and syntax analysis."""

    # Common grammatical markers
    PERFECT_GRAMMAR_MARKERS = {
        # Formal conjunctions and connectors (AI favors these)
        "furthermore", "moreover", "additionally", "in addition",
        "consequently", "therefore", "thus", "hence",
        "nevertheless", "however", "meanwhile", "whereas",
        "although", "notwithstanding", "likewise", "accordingly",

        # Formal phrases
        "in conclusion", "in summary", "in essence",
        "it is evident that", "it is clear that",
        "as a matter of fact", "as previously stated",

        # Passive voice markers
        "is said to", "is thought to", "is believed to",
        "it has been", "has been found to",
    }

    # Informal markers (more human)
    INFORMAL_MARKERS = {
        "gonna", "wanna", "kinda", "sorta", "coulda", "shoulda",
        "y'all", "ain't", "don't", "can't", "won't",
        "ugh", "wow", "oh my", "huh", "hmm",
        "like really", "seriously", "honestly", "actually",
        "LOL", "LMAO", "SMH", "IDK",
    }

    # Grammar error indicators
    GRAMMAR_ERROR_MARKERS = [
        r"their\s+is",  # their is (should be there is)
        r"were\s+writing",  # were writing (double verb)
        r"to\s+be",  # repeated infinitives
        r"subject\s+verb",  # SVO order errors
    ]

    def __init__(self):
        """Initialize grammar analyzer."""
        super().__init__("grammar")

    def _analyze_formality(self, text: str) -> float:
        """Analyze formality level (0=informal, 1=formal)."""
        text_lower = text.lower()

        formal_count = sum(
            len(re.findall(r"\b" + re.escape(marker) + r"\b", text_lower))
            for marker in self.PERFECT_GRAMMAR_MARKERS
        )

        informal_count = sum(
            len(re.findall(r"\b" + re.escape(marker) + r"\b", text_lower))
            for marker in self.INFORMAL_MARKERS
        )

        total = formal_count + informal_count
        if total == 0:
            return 0.5

        return formal_count / total

    def _analyze_sentence_structure(self, text: str) -> float:
        """Analyze sentence structure complexity."""
        sentences = get_sentences(text)
        if not sentences:
            return 0.5

        lengths = [len(s.split()) for s in sentences if s.strip()]
        if not lengths:
            return 0.5

        # AI tends to have consistent, moderate sentence lengths
        # Humans are more varied
        import numpy as np

        avg_length = np.mean(lengths)
        std_length = np.std(lengths)

        # Ideal AI: avg ~15-20 words, low std
        # Ideal human: varied lengths

        if avg_length < 8:
            return 0.3  # Too short (twitter-like)
        elif avg_length > 35:
            return 0.2  # Too long (verbose)
        else:
            # Normalize std: low std → higher AI score
            cv = std_length / max(avg_length, 1)
            return 1.0 - min(cv / 1.5, 1.0)

    def _analyze_punctuation(self, text: str) -> float:
        """Analyze punctuation patterns."""
        punct = count_punctuation(text)
        total_punct = sum(punct.values())
        word_count = max(len(text.split()), 1)

        punct_ratio = total_punct / word_count

        # AI tends to have consistent punctuation
        # Humans are more varied

        if punct_ratio < 0.05:
            return 0.3  # Too little punctuation
        elif punct_ratio > 0.15:
            return 0.4  # Too much punctuation
        else:
            # Check for proper punctuation distribution
            questions = punct.get("questions", 0)
            exclamations = punct.get("exclamations", 0)

            # Few questions/exclamations = more AI-like
            excitement_ratio = (questions + exclamations) / max(total_punct, 1)

            if excitement_ratio < 0.05:
                return 0.7  # Very formal (AI-like)
            else:
                return 0.5

    def _analyze_capitalization(self, text: str) -> float:
        """Analyze capitalization patterns."""
        if has_proper_capitalization(text):
            return 0.7  # Proper capitalization suggests AI or careful writing
        else:
            return 0.4  # Mixed capitalization suggests human/casual

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze grammar and style."""

        formality = self._analyze_formality(text)
        structure = self._analyze_sentence_structure(text)
        punctuation = self._analyze_punctuation(text)
        capitalization = self._analyze_capitalization(text)

        # AI tends to have: high formality, consistent structure, proper punctuation
        # Combine scores with weighted average
        ai_score = (
            0.35 * formality +
            0.30 * structure +
            0.20 * punctuation +
            0.15 * capitalization
        )

        confidence = max(
            abs(formality - 0.5),
            abs(structure - 0.5),
        ) + 0.2

        return self._create_result(
            score=ai_score,
            confidence=min(confidence, 0.95),
            details={
                "formality": formality,
                "sentence_structure": structure,
                "punctuation": punctuation,
                "capitalization": capitalization,
            },
        )
