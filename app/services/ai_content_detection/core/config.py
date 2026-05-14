"""
Centralized configuration management for the AI Content Detection API.
Loads settings from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Main configuration class."""

    # Environment
    ENV = os.getenv("ENV", "development")
    DEBUG = ENV == "development"

    # Server
    SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "7864"))

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # Model paths
    BASE_DIR = Path(os.getenv("BASE_DIR", "./ai_content_detection/model_cache"))
    HF_CACHE = BASE_DIR / "transformers"
    CLASSIFIER_CACHE = BASE_DIR / "classifier"
    PPL_CACHE = BASE_DIR / "ppl"

    # Ensure cache directories exist
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    CLASSIFIER_CACHE.mkdir(parents=True, exist_ok=True)
    PPL_CACHE.mkdir(parents=True, exist_ok=True)

    # Model IDs
    PRIMARY_CLASSIFIER_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"
    BACKUP_CLASSIFIER_MODEL = "openai-community/roberta-base-openai-detector"
    PPL_MODEL_ID = "Qwen/Qwen2.5-0.5B"

    # Text processing
    MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "8000"))
    MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "20"))

    # Device
    DEVICE = os.getenv("DEVICE", "auto")

    # OpenAI configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    _use_openai_env = os.getenv("USE_OPENAI", "1").strip()
    USE_OPENAI = _use_openai_env == "1" and bool(OPENAI_API_KEY)

    # Ensemble weights (default values, can be overridden)
    ENSEMBLE_WEIGHTS = {
        "transformer": 0.35,
        "perplexity": 0.20,
        "grammar": 0.12,
        "topic": 0.10,
        "style": 0.10,
        "spoken": 0.08,
        "openai": 0.05,
    }

    # Thresholds
    AI_THRESHOLD = 0.5
    HUMAN_THRESHOLD = 0.45
    CONFIDENCE_THRESHOLD = 0.65

    # Transcript detection thresholds
    TRANSCRIPT_DISFLUENCY_THRESHOLD = 0.35
    TRANSCRIPT_FORMAL_VOCAB_THRESHOLD = 0.35
    TRANSCRIPT_COLLISION_THRESHOLD = 0.30

    # Transcript-aware weight multipliers
    TRANSCRIPT_WEIGHT_MULTIPLIERS = {
        "spoken": 0.15,  # increase spoken weight
        "transformer": 0.25,  # reduce transformer reliance
        "openai": 0.12,  # increase OpenAI utilization
    }


config = Config()
