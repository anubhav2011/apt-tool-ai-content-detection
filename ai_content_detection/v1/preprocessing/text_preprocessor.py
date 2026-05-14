"""
Text preprocessing and normalization.
Handles text cleaning, validation, and preparation for analysis.
"""

import re
import unicodedata
from typing import Optional

from ..core.config import config
from ..core.logger import get_logger

logger = get_logger(__name__)


class TextPreprocessor:
    """Preprocesses and normalizes text for analysis."""

    MAX_CHARS = config.MAX_TEXT_CHARS
    MIN_CHARS = config.MIN_TEXT_CHARS

    @staticmethod
    def preprocess(text: str) -> Optional[str]:
        """
        Clean and normalize text.

        Args:
            text: Raw input text

        Returns:
            Cleaned text or None if invalid

        Raises:
            ValueError: If text is invalid
        """

        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        # Unicode normalization
        text = unicodedata.normalize("NFKC", text)

        # Normalize line endings
        text = re.sub(r"\r\n|\r", "\n", text)

        # Normalize whitespace (but preserve line structure)
        text = re.sub(r"[^\S\n]+", " ", text)

        # Collapse multiple newlines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove character repetition (e.g., "heeeeey" → "hey")
        text = re.sub(r"(.)\1{3,}", r"\1\1", text)

        # Replace URLs with placeholder
        text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)

        # Strip leading/trailing whitespace
        text = text.strip()

        # Check length constraints
        if len(text) < TextPreprocessor.MIN_CHARS:
            raise ValueError(
                f"Text too short. Minimum {TextPreprocessor.MIN_CHARS} characters required."
            )

        if len(text) > TextPreprocessor.MAX_CHARS:
            # Truncate to max length, trying to end at a sentence boundary
            text = text[: TextPreprocessor.MAX_CHARS]
            last_period = text.rfind(".")
            if last_period > TextPreprocessor.MAX_CHARS * 0.75:
                text = text[: last_period + 1]
            logger.info(
                f"Text truncated to {len(text)} characters",
            )

        return text

    @staticmethod
    def get_word_count(text: str) -> int:
        """Get word count from text."""
        return len(text.split())

    @staticmethod
    def clean_filler_words(text: str, filler_words: set) -> str:
        """
        Remove filler words from text.

        Used for transcript analysis.
        """

        filler_pattern = r"\b(" + "|".join(
            re.escape(f) for f in filler_words
        ) + r")\b"
        cleaned = re.sub(filler_pattern, "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned
