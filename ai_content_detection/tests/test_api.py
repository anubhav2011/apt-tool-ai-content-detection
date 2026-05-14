"""
Tests for API endpoints.
"""

import pytest
from httpx import AsyncClient
from fastapi.testclient import TestClient

import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_content_detection.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


def test_health_check(client):
    """Test health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_detect_valid_text(client):
    """Test detection with valid text."""
    payload = {
        "text": "This is a sample text about machine learning. Machine learning is a subset of artificial intelligence. It uses algorithms to learn from data."
    }

    response = client.post("/api/v1/detect", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert "label" in data
    assert "ai_probability" in data
    assert "human_probability" in data
    assert "confidence" in data
    assert "word_count" in data
    assert "is_transcript" in data
    assert "processing_time_ms" in data

    # Verify probability ranges
    assert 0.0 <= data["ai_probability"] <= 1.0
    assert 0.0 <= data["human_probability"] <= 1.0
    assert 0.0 <= data["confidence"] <= 1.0


def test_detect_short_text(client):
    """Test detection with text that's too short."""
    payload = {"text": "Short text"}

    response = client.post("/api/v1/detect", json=payload)
    assert response.status_code == 400


def test_detect_long_text(client):
    """Test detection with very long text."""
    # Create text longer than MAX_TEXT_CHARS
    long_text = "word " * 2000  # ~10000 chars

    payload = {"text": long_text}

    response = client.post("/api/v1/detect", json=payload)
    assert response.status_code == 200


def test_detect_empty_text(client):
    """Test detection with empty text."""
    payload = {"text": ""}

    response = client.post("/api/v1/detect", json=payload)
    assert response.status_code == 400


def test_detect_human_text(client):
    """Test detection with human-written text."""
    human_text = """
    I really loved my time at the conference last week. The keynote was inspiring,
    and I met so many interesting people. One particular conversation with Dr. Smith
    totally changed how I think about the problem. Anyway, we should definitely
    grab coffee sometime to discuss it further. What do you think?
    """

    payload = {"text": human_text}
    response = client.post("/api/v1/detect", json=payload)
    assert response.status_code == 200


def test_root_endpoint(client):
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "version" in data
