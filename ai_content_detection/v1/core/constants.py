"""
Constants used throughout the application.
"""

# Analyzer result confidence levels
CONFIDENCE_LOW = "low"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_HIGH = "high"

# Detection labels
LABEL_AI = "Likely AI"
LABEL_HUMAN = "Likely Human"
LABEL_MIXED = "Mixed/Uncertain"
LABEL_UNKNOWN = "Unable to Determine"

# Detection categories
CATEGORY_AI = "ai"
CATEGORY_HUMAN = "human"
CATEGORY_MIXED = "mixed"
CATEGORY_UNKNOWN = "unknown"

# Analyzer names
ANALYZER_TRANSFORMER = "transformer"
ANALYZER_PERPLEXITY = "perplexity"
ANALYZER_GRAMMAR = "grammar"
ANALYZER_TOPIC = "topic"
ANALYZER_STYLE = "style"
ANALYZER_SPOKEN = "spoken"
ANALYZER_OPENAI = "openai"

# API response status codes
STATUS_SUCCESS = "success"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"

# Request/Response field names
FIELD_TEXT = "text"
FIELD_LABEL = "label"
FIELD_AI_PROBABILITY = "ai_probability"
FIELD_HUMAN_PROBABILITY = "human_probability"
FIELD_CONFIDENCE = "confidence"
FIELD_CONFIDENCE_LEVEL = "confidence_level"
FIELD_SIGNALS = "signals"
FIELD_WEIGHTS = "weights"
FIELD_PROCESSING_TIME = "processing_time_ms"
FIELD_WORD_COUNT = "word_count"
FIELD_IS_TRANSCRIPT = "is_transcript"
FIELD_ERROR = "error"

# Timeout settings (seconds)
ANALYZER_TIMEOUT = 30
DETECTION_TIMEOUT = 60

# Batch processing
MAX_BATCH_SIZE = 100
