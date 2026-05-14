"""
OpenAI LLM-based linguistic analyzer.
Uses GPT to perform linguistic analysis on text.
"""

import json
import asyncio
from typing import Dict, Any, Optional

from .base_analyzer import BaseAnalyzer
from ..core.config import config
from ..core.logger import get_logger

logger = get_logger(__name__)


class OpenAIAnalyzer(BaseAnalyzer):
    """LLM-based linguistic analysis using OpenAI."""

    def __init__(self):
        """Initialize OpenAI analyzer."""
        super().__init__("openai")
        self.client = None
        self._initialized = False

    def _initialize_client(self) -> bool:
        """Initialize OpenAI client if not already done."""
        if self._initialized:
            return self.client is not None

        if not config.USE_OPENAI or not config.OPENAI_API_KEY:
            logger.warning("OpenAI not configured or disabled")
            self._initialized = True
            return False

        try:
            from openai import AsyncOpenAI

            self.client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
            self._initialized = True
            logger.info("OpenAI client initialized")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            self._initialized = True
            return False

    def _create_prompt(self, text: str, is_transcript: bool = False) -> str:
        """Create analysis prompt for OpenAI."""

        transcript_note = ""
        if is_transcript:
            transcript_note = "\nNote: This text appears to be a spoken transcript. Analyze accordingly."

        prompt = f"""Analyze the following text for indicators of AI generation vs human writing.

Provide a JSON response with these fields:
- ai_probability (0.0-1.0): Likelihood this is AI-generated
- formality_score (0.0-1.0): How formal the writing is
- vocabulary_richness (0.0-1.0): Diversity of vocabulary
- structural_complexity (0.0-1.0): Complexity of sentence structure
- reasoning: Brief explanation of your assessment

Text to analyze:
---
{text[:2000]}
---

Respond with valid JSON only.{transcript_note}"""

        return prompt

    async def _call_openai(self, prompt: str, max_retries: int = 2) -> Optional[Dict[str, Any]]:
        """Call OpenAI API with retry logic."""

        if not self.client:
            return None

        for attempt in range(max_retries):
            try:
                response = await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=config.OPENAI_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                        max_tokens=500,
                    ),
                    timeout=15,
                )

                content = response.choices[0].message.content
                result = json.loads(content)
                return result

            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON from OpenAI (attempt {attempt + 1})")
                continue

            except asyncio.TimeoutError:
                logger.warning(f"OpenAI timeout (attempt {attempt + 1})")
                continue

            except Exception as e:
                logger.warning(f"OpenAI API error (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    break
                await asyncio.sleep(0.5)

        return None

    async def analyze(self, text: str, is_transcript: bool = False) -> Dict[str, Any]:
        """Analyze text using OpenAI."""

        if not self._initialize_client():
            # OpenAI not available
            return self._create_result(
                score=0.5,
                confidence=0.2,
                details={"error": "OpenAI not configured"},
            )

        try:
            prompt = self._create_prompt(text, is_transcript)
            result = await self._call_openai(prompt)

            if result is None:
                return self._create_result(
                    score=0.5,
                    confidence=0.3,
                    details={"error": "OpenAI API call failed"},
                )

            ai_prob = float(result.get("ai_probability", 0.5))
            formality = float(result.get("formality_score", 0.5))
            vocab = float(result.get("vocabulary_richness", 0.5))
            complexity = float(result.get("structural_complexity", 0.5))
            reasoning = str(result.get("reasoning", ""))

            # Adjust score based on context
            if is_transcript:
                # Transcripts of AI content should score higher on AI detection
                ai_prob = min(ai_prob * 1.2, 1.0)

            confidence = max(
                abs(ai_prob - 0.5),
                abs(formality - 0.5),
            ) + 0.15

            return self._create_result(
                score=ai_prob,
                confidence=min(confidence, 0.9),
                details={
                    "ai_probability": ai_prob,
                    "formality": formality,
                    "vocabulary_richness": vocab,
                    "structural_complexity": complexity,
                    "reasoning": reasoning,
                },
            )

        except Exception as e:
            logger.error(f"OpenAI analyzer error: {e}")
            return self._create_result(
                score=0.5,
                confidence=0.2,
                details={"error": str(e)},
            )
