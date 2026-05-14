"""
Spoken transcript analyzer.
Detects if text is a spoken transcript of someone reading AI content.
"""

import re
from collections import Counter
from typing import Dict, Any

import numpy as np

from .base_analyzer import BaseAnalyzer
from ..core.logger import get_logger
from ..utils.text_utils import get_alpha_words, get_sentences

logger = get_logger(__name__)


class SpokenAnalyzer(BaseAnalyzer):
    """Spoken transcript and phone-cheating detection."""

    # Filler/disfluency words typical of spoken speech
    FILLER_WORDS = {
        "um", "uh", "umm", "uhh", "hmm", "like", "okay", "ok", "right",
        "so", "basically", "actually", "literally", "you know", "i mean",
        "kind of", "sort of", "you see", "well", "alright", "yeah", "yep",
        "just", "simply", "now", "then", "also", "again",
    }

    # Transition phrases typical of reading from AI
    SPOKEN_TRANSITIONS = {
        "first of all", "first", "second", "third", "finally",
        "for example", "for instance", "in other words",
        "as i said", "as we know", "as we can see", "as i mentioned",
        "in simple terms", "to put it simply", "basically",
        "moving on", "coming back to", "let me explain",
    }

    # Formal/AI vocabulary that survives speech
    FORMAL_AI_VOCAB = {
        "utilize", "implement", "facilitate", "optimize", "enhance",
        "leverage", "integrate", "demonstrate", "indicate", "enable",
        "ensure", "streamline", "comprehensive", "robust", "efficiently",
        "furthermore", "moreover", "additionally", "therefore", "thus",
        "consequently", "however", "nevertheless", "overall", "ultimately",
        "significantly", "effectively", "specifically", "notably",
        "algorithm", "neural", "network", "dataset", "model",
        "functionality", "parameters", "output", "input", "process",
        "mechanism", "approach", "methodology", "framework", "system",
    }

    # STT structural artifacts patterns
    STT_PATTERNS = [
        r"\b(um+|uh+|hmm+)\b",
        r"\b(you know|i mean|kind of|sort of)\b",
        r"\b(okay so|so basically|right so)\b",
        r"(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)\s+(\w)(?!\s*[.!?])",
        r"(?<![.!?])\n",
    ]

    def __init__(self):
        """Initialize spoken analyzer."""
        super().__init__("spoken")

    def _analyze_disfluency(self, text: str) -> float:
        """Analyze speech disfluency density."""
        text_lower = text.lower()
        words = get_alpha_words(text)
        if not words:
            return 0.0

        filler_count = sum(1 for w in words if w in self.FILLER_WORDS)

        # Add transition phrase counts
        for phrase in self.SPOKEN_TRANSITIONS:
            filler_count += len(re.findall(r"\b" + re.escape(phrase) + r"\b", text_lower))

        filler_rate = filler_count / len(words)
        return float(np.clip(filler_rate / 0.08, 0, 1))

    def _analyze_formal_vocab_density(self, text: str) -> float:
        """Analyze formal/AI vocabulary density."""
        words = get_alpha_words(text)
        if not words:
            return 0.0

        formal_count = sum(1 for w in words if w in self.FORMAL_AI_VOCAB)
        formal_rate = formal_count / len(words)

        return float(np.clip(formal_rate / 0.06, 0, 1))

    def _analyze_stt_artifacts(self, text: str) -> float:
        """Analyze speech-to-text artifacts."""
        text_lower = text.lower()
        sentences = get_sentences(text)
        if not sentences:
            return 0.0

        stt_hits = sum(
            len(re.findall(p, text_lower)) for p in self.STT_PATTERNS
        )

        stt_rate = stt_hits / max(len(sentences), 1)
        return float(np.clip(stt_rate / 3.0, 0, 1))

    def _analyze_punctuation_errors(self, text: str) -> float:
        """Analyze missing/incorrect punctuation."""
        sentences = get_sentences(text)
        if not sentences:
            return 0.0

        no_punct = sum(
            1 for s in sentences
            if s.strip() and s.strip()[-1] not in ".!?,"
        )

        no_punct_rate = no_punct / len(sentences)
        return float(np.clip(no_punct_rate / 0.60, 0, 1))

    def _analyze_capitalization_errors(self, text: str) -> float:
        """Analyze capitalization errors."""
        sentences = get_sentences(text)
        if not sentences:
            return 0.0

        cap_errors = sum(
            1 for s in sentences
            if s.strip() and s.strip()[0].islower()
        )

        cap_err_rate = cap_errors / len(sentences)
        return float(np.clip(cap_err_rate / 0.50, 0, 1))

    def _analyze_self_correction(self, text: str) -> float:
        """Analyze self-correction patterns."""
        self_correction_patterns = [
            r"\b(\w+)\s+i\s+mean\s+\1\b",
            r"\b(the|a|an)\s+\1\b",
            r"\bsorry\b",
            r"\blet me\s+(re|re-|start|say)\b",
            r"\bwhat i (meant|wanted)\b",
        ]

        correction_hits = sum(
            len(re.findall(p, text.lower())) for p in self_correction_patterns
        )

        return float(np.clip(correction_hits / 3.0, 0, 1))

    def _analyze_sentence_length_chaos(self, text: str) -> float:
        """Analyze sentence length variance."""
        sentences = get_sentences(text)
        if len(sentences) < 3:
            return 0.5

        lengths = [len(s.split()) for s in sentences if s.strip()]
        if len(lengths) < 3:
            return 0.5

        cv_lengths = np.std(lengths) / max(np.mean(lengths), 1)
        return float(np.clip(cv_lengths / 1.0, 0, 1))

    def _analyze_repetition_while_reading(self, text: str) -> float:
        """Analyze word repetition patterns."""
        words = get_alpha_words(text)
        if not words:
            return 0.0

        content_words = [
            w for w in words
            if w not in {"the", "a", "an", "is", "are", "was", "were",
                        "in", "on", "of", "to", "and", "or", "for",
                        "it", "its", "this", "that"} and len(w) > 3
        ]

        if not content_words:
            return 0.0

        freq = Counter(content_words)
        top_freq = freq.most_common(1)[0][1]
        read_repeat_rate = top_freq / len(content_words)

        return float(np.clip(read_repeat_rate / 0.15, 0, 1))

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze for spoken transcript characteristics."""

        # Compute individual signals
        disfluency = self._analyze_disfluency(text)
        formal_vocab = self._analyze_formal_vocab_density(text)
        stt_artifacts = self._analyze_stt_artifacts(text)
        punct_errors = self._analyze_punctuation_errors(text)
        cap_errors = self._analyze_capitalization_errors(text)
        corrections = self._analyze_self_correction(text)
        length_chaos = self._analyze_sentence_length_chaos(text)
        repetition = self._analyze_repetition_while_reading(text)

        # Collision score: HIGH disfluency + HIGH formal vocab = reading AI aloud
        collision_score = float(np.clip(
            disfluency * formal_vocab * 2.5, 0, 1
        ))

        # Overall spoken-AI score
        spoken_ai_score = float(np.clip(
            0.35 * collision_score +
            0.20 * disfluency +
            0.15 * formal_vocab +
            0.10 * length_chaos +
            0.10 * (stt_artifacts + punct_errors + cap_errors) / 3 +
            0.10 * repetition,
            0, 1
        ))

        confidence = max(disfluency, formal_vocab, collision_score) + 0.1

        return self._create_result(
            score=spoken_ai_score,
            confidence=min(confidence, 0.95),
            details={
                "disfluency_score": disfluency,
                "formal_vocab_score": formal_vocab,
                "collision_score": collision_score,
                "stt_artifacts": stt_artifacts,
                "punct_errors": punct_errors,
                "cap_errors": cap_errors,
                "self_corrections": corrections,
                "length_chaos": length_chaos,
                "repetition": repetition,
            },
        )
