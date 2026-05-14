"""
Transformer-based AI text classifier.
Uses RoBERTa models for primary and backup classification.
"""

import torch
import threading
from typing import Dict, Any, Optional, Tuple

from .base_analyzer import BaseAnalyzer
from ..core.config import config
from ..core.logger import get_logger

logger = get_logger(__name__)


class TransformerAnalyzer(BaseAnalyzer):
    """RoBERTa-based text classification analyzer."""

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
        """Initialize transformer analyzer."""
        if not hasattr(self, "_initialized"):
            super().__init__("transformer")
            self.model = None
            self.tokenizer = None
            self.model_id = None
            self._initialized = True
            self._model_lock = threading.Lock()

    def _load_model(self) -> bool:
        """Load transformer model."""
        if self.model is not None:
            return True

        with self._model_lock:
            if self.model is not None:
                return True

            try:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )

                for model_id in [config.PRIMARY_CLASSIFIER_MODEL, config.BACKUP_CLASSIFIER_MODEL]:
                    try:
                        logger.info(f"Loading classifier: {model_id}")
                        self.tokenizer = AutoTokenizer.from_pretrained(
                            model_id,
                            cache_dir=str(config.HF_CACHE),
                        )
                        self.model = AutoModelForSequenceClassification.from_pretrained(
                            model_id,
                            cache_dir=str(config.HF_CACHE),
                            ignore_mismatched_sizes=True,
                        )
                        self.model.eval()

                        if torch.cuda.is_available():
                            self.model.cuda()
                            logger.info("Model loaded on GPU")
                        else:
                            logger.info("Model loaded on CPU")

                        self.model_id = model_id
                        return True

                    except Exception as e:
                        logger.warning(f"Failed to load {model_id}: {e}")
                        continue

                logger.error("Failed to load any classifier model")
                return False

            except Exception as e:
                logger.error(f"Model loading failed: {e}")
                return False

    def _predict(self, text: str) -> Tuple[float, float]:
        """Predict AI vs Human probability."""
        if not self._load_model():
            logger.warning("Model not available, returning neutral prediction")
            return 0.5, 0.5

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            )

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits[0]
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            # Find AI index from model config
            ai_idx = 1
            id2label = getattr(self.model.config, "id2label", {})
            for idx, label in id2label.items():
                label_str = str(label).lower()
                if any(x in label_str for x in ["ai", "fake", "generated", "machine"]):
                    ai_idx = int(idx)
                    break

            if len(probs) >= 2:
                ai_prob = float(probs[ai_idx])
                human_prob = float(1.0 - ai_prob)
            else:
                # Sigmoid fallback
                ai_prob = float(1.0 / (1.0 + torch.exp(-logits[0]).item()))
                human_prob = 1.0 - ai_prob

            return ai_prob, human_prob

        except Exception as e:
            logger.warning(f"Prediction error: {e}")
            return 0.5, 0.5

    async def analyze(self, text: str) -> Dict[str, Any]:
        """Analyze text for AI generation."""

        ai_prob, human_prob = self._predict(text)

        # Score is AI probability
        score = ai_prob
        confidence = max(ai_prob, human_prob)

        return self._create_result(
            score=score,
            confidence=confidence,
            details={
                "ai_probability": ai_prob,
                "human_probability": human_prob,
                "model_id": self.model_id,
            },
        )

    async def analyze_cleaned(self, text: str) -> Dict[str, Any]:
        """Analyze cleaned text (filler words removed)."""
        ai_prob, human_prob = self._predict(text)
        score = ai_prob
        confidence = max(ai_prob, human_prob)

        return self._create_result(
            score=score,
            confidence=confidence,
            details={
                "ai_probability": ai_prob,
                "human_probability": human_prob,
                "model_id": self.model_id,
                "text_type": "cleaned",
            },
        )
