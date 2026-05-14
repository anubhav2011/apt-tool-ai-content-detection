"""
Main detection service orchestrating the analysis pipeline.
Coordinates preprocessing, transcript detection, and analyzer execution.
"""

import time
import asyncio
from typing import Dict, Any, Optional

from ..core.config import config
from ..core.logger import get_logger
from ..core.exceptions import (
    InvalidInputException,
    AnalysisException,
    ProcessingTimeoutException,
)
from ..preprocessing import TextPreprocessor
from ..analyzers import (
    TransformerAnalyzer,
    PerplexityAnalyzer,
    GrammarAnalyzer,
    TopicAnalyzer,
    StyleAnalyzer,
    SpokenAnalyzer,
    OpenAIAnalyzer,
)
from ..utils.async_utils import gather_with_timeout
from .ensemble_service import EnsembleService

logger = get_logger(__name__)


class DetectionService:
    """Main orchestration service for AI content detection."""

    def __init__(self):
        """Initialize detection service."""
        self.logger = get_logger("service.detection")

        # Initialize analyzers (singletons)
        self.transformer = TransformerAnalyzer()
        self.perplexity = PerplexityAnalyzer()
        self.grammar = GrammarAnalyzer()
        self.topic = TopicAnalyzer()
        self.style = StyleAnalyzer()
        self.spoken = SpokenAnalyzer()
        self.openai = OpenAIAnalyzer()

        # Initialize ensemble service
        self.ensemble = EnsembleService()

        self.preprocessor = TextPreprocessor()

    async def detect(
        self,
        text: str,
        timeout: int = config.ANALYZER_TIMEOUT,
        return_details: bool = True,
    ) -> Dict[str, Any]:
        """
        Analyze text for AI generation.

        Args:
            text: Input text to analyze
            timeout: Analysis timeout in seconds
            return_details: Whether to include detailed signal information

        Returns:
            Dictionary with detection results

        Raises:
            InvalidInputException: If text is invalid
            AnalysisException: If analysis fails
            ProcessingTimeoutException: If analysis times out
        """

        start_time = time.time()

        try:
            # ────────────────────────────────────────────────────
            # 1. Preprocess text
            # ────────────────────────────────────────────────────

            self.logger.info("Preprocessing text")

            try:
                preprocessed_text = self.preprocessor.preprocess(text)
            except ValueError as e:
                raise InvalidInputException(str(e))

            word_count = self.preprocessor.get_word_count(preprocessed_text)

            # ────────────────────────────────────────────────────
            # 2. Detect if text is a spoken transcript
            # ────────────────────────────────────────────────────

            self.logger.info("Detecting transcript")

            transcript_result = await self._run_with_timeout(
                self.spoken.analyze(preprocessed_text),
                timeout=10,
            )

            if transcript_result is None:
                is_transcript = False
                spoken_signal = 0.5
            else:
                spoken_signal = transcript_result.get("score", 0.5)
                # Threshold for transcript detection
                is_transcript = (
                    transcript_result.get("details", {}).get("collision_score", 0) > 0.30
                    and transcript_result.get("details", {}).get("disfluency_score", 0) > 0.35
                    and transcript_result.get("details", {}).get("formal_vocab_score", 0) > 0.35
                )

            self.logger.info(f"Transcript detected: {is_transcript}")

            # ────────────────────────────────────────────────────
            # 3. Run all analyzers in parallel
            # ────────────────────────────────────────────────────

            self.logger.info("Running analyzers in parallel")

            # Create analyzer tasks
            analyzer_tasks = [
                self.transformer.analyze(preprocessed_text),
                self.perplexity.analyze(preprocessed_text),
                self.grammar.analyze(preprocessed_text),
                self.topic.analyze(preprocessed_text),
                self.style.analyze(preprocessed_text),
                # Spoken already analyzed above
                asyncio.sleep(0),  # Placeholder for spoken (already computed)
            ]

            # Add OpenAI analyzer if enabled
            if config.USE_OPENAI:
                analyzer_tasks.append(
                    self.openai.analyze(preprocessed_text, is_transcript)
                )

            # Run with timeout
            results = await self._run_with_timeout(
                gather_with_timeout(
                    *analyzer_tasks,
                    timeout=timeout,
                    return_exceptions=True,
                ),
                timeout=timeout,
            )

            if results is None:
                raise ProcessingTimeoutException("Analyzer execution timed out")

            # ────────────────────────────────────────────────────
            # 4. Process analyzer results
            # ────────────────────────────────────────────────────

            signals = {}
            signal_details = {}

            analyzer_names = [
                "transformer",
                "perplexity",
                "grammar",
                "topic",
                "style",
                "spoken",
                "openai" if config.USE_OPENAI else None,
            ]
            analyzer_names = [n for n in analyzer_names if n is not None]

            for i, (name, result) in enumerate(zip(analyzer_names, results)):
                if isinstance(result, Exception):
                    self.logger.warning(f"Analyzer {name} failed: {result}")
                    signals[name] = 0.5
                    signal_details[name] = {"error": str(result)}
                elif name == "spoken" and i == 5:
                    # Use pre-computed spoken result
                    if transcript_result is not None:
                        signals[name] = transcript_result.get("score", 0.5)
                        signal_details[name] = transcript_result.get("details", {})
                    else:
                        signals[name] = 0.5
                        signal_details[name] = {}
                elif isinstance(result, dict):
                    signals[name] = result.get("score", 0.5)
                    signal_details[name] = result.get("details", {})
                else:
                    signals[name] = 0.5
                    signal_details[name] = {}

            self.logger.info(f"Analyzer results: {signals}")

            # ────────────────────────────────────────────────────
            # 5. Ensemble and combine signals
            # ────────────────────────────────────────────────────

            self.logger.info("Combining signals via ensemble")

            ensemble_result = self.ensemble.combine_signals(
                signals,
                is_transcript=is_transcript,
            )

            # ────────────────────────────────────────────────────
            # 6. Build response
            # ────────────────────────────────────────────────────

            processing_time_ms = (time.time() - start_time) * 1000

            response = {
                "label": ensemble_result["label"],
                "ai_probability": ensemble_result["ai_probability"],
                "human_probability": ensemble_result["human_probability"],
                "confidence": ensemble_result["confidence"],
                "confidence_level": ensemble_result["confidence_level"],
                "word_count": word_count,
                "is_transcript": is_transcript,
                "processing_time_ms": int(processing_time_ms),
            }

            if return_details:
                response["signals"] = signals
                response["signal_details"] = signal_details if is_transcript else {}
                response["weights"] = ensemble_result["weights_used"]

            self.logger.info(
                f"Detection complete | label={response['label']} | ai_prob={response['ai_probability']:.3f} | confidence={response['confidence']:.3f} | time={processing_time_ms:.0f}ms"
            )

            return response

        except InvalidInputException:
            raise

        except ProcessingTimeoutException:
            raise

        except Exception as e:
            self.logger.error(f"Detection error: {e}", exc_info=True)
            raise AnalysisException(f"Detection failed: {str(e)}")

    async def _run_with_timeout(
        self,
        coro,
        timeout: int = 30,
        default: Any = None,
    ) -> Any:
        """Run coroutine with timeout."""
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            self.logger.warning(f"Operation timed out after {timeout}s")
            return default
