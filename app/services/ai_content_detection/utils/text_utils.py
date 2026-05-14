"""
Text utility functions.
"""

import re
from typing import List, Dict
from collections import Counter


def get_sentences(text: str) -> List[str]:
    """Extract sentences from text."""
    try:
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)
    except Exception:
        # Fallback: split by sentence punctuation
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if s.strip()]


def get_words(text: str) -> List[str]:
    """Extract words from text."""
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except Exception:
        # Fallback: split by whitespace
        return text.split()


def get_alpha_words(text: str) -> List[str]:
    """Extract alphabetic words only."""
    words = get_words(text.lower())
    return [w for w in words if w.isalpha()]


def calculate_average_word_length(text: str) -> float:
    """Calculate average word length."""
    words = get_words(text)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def calculate_sentence_lengths(text: str) -> List[int]:
    """Calculate word count per sentence."""
    sentences = get_sentences(text)
    return [len(s.split()) for s in sentences if s.strip()]


def calculate_vocabulary_richness(text: str) -> float:
    """Calculate vocabulary richness (unique words / total words)."""
    words = get_alpha_words(text)
    if not words:
        return 0.0
    unique_words = len(set(words))
    return unique_words / len(words)


def find_repeated_words(text: str, top_n: int = 10) -> Dict[str, int]:
    """Find most common words."""
    words = get_alpha_words(text)
    if not words:
        return {}

    # Filter out very common words
    common_words = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "of",
        "to", "and", "or", "for", "it", "its", "this", "that", "with",
    }

    content_words = [w for w in words if w not in common_words and len(w) > 3]
    if not content_words:
        return {}

    freq = Counter(content_words)
    return dict(freq.most_common(top_n))


def count_punctuation(text: str) -> Dict[str, int]:
    """Count punctuation marks."""
    return {
        "periods": len(re.findall(r"\.", text)),
        "commas": len(re.findall(r",", text)),
        "exclamations": len(re.findall(r"!", text)),
        "questions": len(re.findall(r"\?", text)),
        "semicolons": len(re.findall(r";", text)),
        "colons": len(re.findall(r":", text)),
    }


def has_proper_capitalization(text: str) -> bool:
    """Check if text has proper capitalization patterns."""
    sentences = get_sentences(text)
    if not sentences:
        return True

    properly_capped = sum(
        1 for s in sentences
        if s.strip() and s.strip()[0].isupper()
    )

    return properly_capped / len(sentences) >= 0.8
