"""
Tests for detection service.
"""

import pytest
import asyncio

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_content_detection.v1.services import DetectionService
from ai_content_detection.v1.preprocessing import TextPreprocessor


@pytest.fixture
def service():
    """Create detection service."""
    return DetectionService()


@pytest.fixture
def preprocessor():
    """Create text preprocessor."""
    return TextPreprocessor()


@pytest.mark.asyncio
async def test_detection_basic(service):
    """Test basic detection."""
    text = "This is a test text about artificial intelligence. AI is transforming the world."

    result = await service.detect(text, return_details=True)

    assert "label" in result
    assert "ai_probability" in result
    assert "human_probability" in result
    assert "confidence" in result
    assert "word_count" in result
    assert "is_transcript" in result


@pytest.mark.asyncio
async def test_detection_ai_text(service):
    """Test detection of AI-generated text."""
    ai_text = """
    In conclusion, the advancement of artificial intelligence has significantly impacted
    various sectors of society. Furthermore, the integration of machine learning algorithms
    has facilitated enhanced efficiency in data processing. Moreover, the implementation of
    neural networks has demonstrated remarkable results in pattern recognition tasks.
    """

    result = await service.detect(ai_text, return_details=True)
    assert result["ai_probability"] >= 0.3  # Should lean toward AI


@pytest.mark.asyncio
async def test_detection_human_text(service):
    """Test detection of human text."""
    human_text = """
    You know, I was just thinking about how crazy everything has been lately.
    Like, seriously, who would have thought? Anyway, I really wanted to tell you
    about this thing that happened to me yesterday. It was kinda funny, honestly.
    """

    result = await service.detect(human_text, return_details=True)
    assert "label" in result


@pytest.mark.asyncio
async def test_transcript_detection(service):
    """Test transcript detection."""
    transcript = """
    Um, so basically, the first thing you need to understand is that AI, I mean,
    artificial intelligence, is really transforming everything. You know? Like, literally
    everything. So, uh, furthermore, and I mean this, the implementation of these systems
    has been, you know, quite significant. Right? So anyway, we can see that the future is,
    um, basically going to be driven by these technologies, I mean, like, machine learning.
    """

    result = await service.detect(transcript, return_details=True)
    # Transcript detection should identify this pattern
    assert "is_transcript" in result


def test_text_preprocessing_valid(preprocessor):
    """Test valid text preprocessing."""
    text = "This is a valid text with proper content."

    result = preprocessor.preprocess(text)

    assert result is not None
    assert len(result) >= 20


def test_text_preprocessing_short(preprocessor):
    """Test preprocessing of too-short text."""
    text = "Short text"

    with pytest.raises(ValueError):
        preprocessor.preprocess(text)


def test_text_preprocessing_url_removal(preprocessor):
    """Test URL removal during preprocessing."""
    text = "Check out https://example.com for more info. This is a long text to meet minimum length requirements."

    result = preprocessor.preprocess(text)

    assert "[URL]" in result
    assert "https://" not in result


def test_text_preprocessing_unicode_normalization(preprocessor):
    """Test unicode normalization."""
    # Composed form
    text = "Café is a great place. This is additional text to meet minimum length."

    result = preprocessor.preprocess(text)

    assert result is not None
    assert "Caf" in result  # Normalized form


def test_word_count(preprocessor):
    """Test word counting."""
    text = "one two three four five"
    count = preprocessor.get_word_count(text)
    assert count == 5
