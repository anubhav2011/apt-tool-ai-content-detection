"""
Perplexity scoring analyzer.
Uses language model perplexity to detect AI text.
"""

import math
import torch
import threading
from typing import Dict, Any, Optional, List

import numpy as np

from .base_analyzer import BaseAnalyzer
from ..core.config import config
from ..core.logger import get_logger
from ..utils.text_utils import get_sentences

logger = get_logger(__name__)


class PerplexityAnalyzer(BaseAnalyzer):
    """Perplexity-based text analysis."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize perplexity analyzer."""
        if not hasattr(self, "_initialized"):
            super().__init__("perplexity")
            self.model = None
            self.tokenizer = None
            self._initialized = True
            self._model_lock = threading.Lock()

    def _load_model(self) -> bool:
        """Load perplexity model."""
        if self.model is not None:
            return True

        with self._model_lock:
            if self.model is not None:
                return True

            try:
                from transformers import (
                    AutoModelForCausalLM,
                    AutoTokenizer,
                )

                logger.info(f"Loading PPL model: {config.PPL_MODEL_ID}")

                self.tokenizer = AutoTokenizer.from_pretrained(
                    config.PPL_MODEL_ID,
                    cache_dir=str(config.HF_CACHE),
                    trust_remote_code=True,
                )

                self.model = AutoModelForCausalLM.from_pretrained(
                    config.PPL_MODEL_ID,
                    cache_dir=str(config.HF_CACHE),
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                )

                self.model.eval()

                if torch.cuda.is_available():
                    self.model.cuda()
                    logger.info("PPL model loaded on GPU")
                else:
                    logger.info("PPL model loaded on CPU")

                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = (
                        self.tokenizer.eos_token or "<|endoftext|>"
                    )

                return True

            except Exception as e:
                logger.error(f"PPL model loading failed: {e}")
                return False

    def _compute_sentence_ppl(self, sentence: str) -> Optional[float]:
        """Compute perplexity for a single sentence."""
        try:
            if len(sentence.split()) < 4:
                return None

            enc = self.tokenizer(
                sentence,
                return_tensors="pt",
                truncation=True,
                max_length=256,
            )

            ids = enc.input_ids
            if torch.cuda.is_available():
                ids = ids.cuda()

            if ids.size(1) < 3:
                return None

            with torch.no_grad():
                loss = self.model(ids, labels=ids.clone()).loss

            return float(math.exp(loss.item()))

        except Exception:
            return None

    def _score_ppl(self, ppl: float) -> float:
        """Convert perplexity to AI probability score."""
        # Higher perplexity = lower probability of AI text
        # Empirically, AI text has lower perplexity (more predictable)
        # Human text has higher perplexity (more varied)

        if ppl <= 0:
            return 0.5

        # Normalize perplexity to [0, 1]
        # ppl < 50: likely AI (score ~0.8)
        # ppl = 100: uncertain (score ~0.5)
        # ppl > 200: likely human (score ~0.2)

        log_ppl = math.log(max(ppl, 1.0))
        log_threshold = math.log(100.0)

        # Scale: log(50) to log(200) maps to 1.0 to 0.0
        score = 1.0 - min(max((log_ppl - math.log(30)) / (math.log(200) - math.log(30)), 0), 1)

        return float(np.clip(score, 0.0, 1.0))

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze text using perplexity."""

        if not self._load_model():
            logger.warning("PPL model not available")
            return self._create_result(
                score=0.5,
                confidence=0.3,
                details={"error": "Model not available"},
            )

        try:
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = (
                    self.tokenizer.eos_token or "<|endoftext|>"
                )

            enc = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )

            ids = enc.input_ids
            attention_mask = enc.attention_mask

            if torch.cuda.is_available():
                ids = ids.cuda()
                attention_mask = attention_mask.cuda()

            with torch.no_grad():
                loss = self.model(
                    ids,
                    attention_mask=attention_mask,
                    labels=ids.clone(),
                ).loss.item()

            raw_ppl = float(math.exp(min(loss, 10)))
            global_score = self._score_ppl(raw_ppl)

        except Exception as e:
            logger.warning(f"PPL computation failed: {e}")
            raw_ppl = 200.0
            global_score = 0.5

        # Sentence-level variance
        try:
            sentences = get_sentences(text)
            valid_sentences = [s for s in sentences if len(s.split()) >= 4]

            sentence_ppls = []
            for sentence in valid_sentences[:20]:  # Limit to first 20 sentences
                ppl = self._compute_sentence_ppl(sentence)
                if ppl is not None:
                    sentence_ppls.append(ppl)

            if len(sentence_ppls) >= 3:
                variance = float(np.std(sentence_ppls))
                mean_ppl = float(np.mean(sentence_ppls))
                cv = variance / max(mean_ppl, 1.0)
                variance_score = float(np.clip(cv / 1.0, 0.0, 1.0))
            else:
                variance = -1.0
                variance_score = 0.5

        except Exception as e:
            logger.warning(f"Sentence PPL analysis failed: {e}")
            variance = -1.0
            variance_score = 0.5

        # Ensemble score
        ensemble_score = 0.6 * global_score + 0.4 * variance_score
        confidence = max(abs(global_score - 0.5), abs(variance_score - 0.5)) + 0.2

        return self._create_result(
            score=ensemble_score,
            confidence=np.clip(confidence, 0.3, 0.95),
            details={
                "global_ppl": raw_ppl,
                "global_score": global_score,
                "variance_score": variance_score,
                "sentence_count": len(valid_sentences),
                "valid_ppls": len(sentence_ppls),
            },
        )
