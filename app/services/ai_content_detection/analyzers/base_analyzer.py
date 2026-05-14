"""
Base analyzer class for all AI detection analyzers.
Provides common interface and utilities.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
from datetime import datetime
import time

from ..core.logger import get_logger

logger = get_logger(__name__)


class BaseAnalyzer(ABC):
    """Abstract base class for all analyzers."""

    def __init__(self, name: str):
        """Initialize analyzer."""
        self.name = name
        self.logger = get_logger(f"analyzer.{name}")

    @abstractmethod
    async def analyze(self, text: str) -> Dict[str, Any]:
        """
        Analyze text and return results.

        Must be implemented by subclasses.

        Args:
            text: Preprocessed text to analyze

        Returns:
            Dictionary with analysis results including:
            - score: float (0.0-1.0), AI probability
            - confidence: float (0.0-1.0)
            - details: dict, analyzer-specific details
        """

        pass

    def _create_result(
        self,
        score: float,
        confidence: float = 1.0,
        details: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Create standard result dictionary."""

        return {
            "name": self.name,
            "score": float(max(0.0, min(1.0, score))),
            "confidence": float(max(0.0, min(1.0, confidence))),
            "details": details or {},
            "timestamp": datetime.utcnow().isoformat(),
        }

    async def log_analysis(
        self,
        text: str,
        result: Dict[str, Any],
        duration_ms: float,
    ) -> None:
        """Log analysis execution."""

        self.logger.info(
            f"Analysis complete | score={result['score']:.3f} | confidence={result['confidence']:.3f} | duration={duration_ms:.1f}ms"
        )
