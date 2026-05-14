"""
Request/response data models using Pydantic.
"""

from pydantic import BaseModel, Field


class DetectionRequest(BaseModel):
    """Request model for text detection."""

    text: str = Field(
        ...,
        min_length=20,
        max_length=8000,
        description="Text to analyze for AI generation",
    )

    class Config:
        """Pydantic configuration."""

        schema_extra = {
            "example": {
                "text": "This is a sample text to analyze for AI generation."
            }
        }


class AnalyzerSignal(BaseModel):
    """Single analyzer signal in response."""

    score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    details: dict = Field(default_factory=dict)


class DetectionResponse(BaseModel):
    """Response model for text detection."""

    label: str = Field(..., description="Detection label: 'Likely AI', 'Likely Human', or 'Mixed/Uncertain'")
    ai_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of AI generation")
    human_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of human writing")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence in prediction")
    confidence_level: str = Field(..., description="Confidence level: 'low', 'medium', or 'high'")
    word_count: int = Field(..., ge=0, description="Number of words in input")
    is_transcript: bool = Field(..., description="Whether text appears to be a spoken transcript")
    signals: dict = Field(default_factory=dict, description="Detailed signals from each analyzer")
    weights: dict = Field(default_factory=dict, description="Weights used in ensemble")
    processing_time_ms: int = Field(..., ge=0, description="Processing time in milliseconds")

    class Config:
        """Pydantic configuration."""

        schema_extra = {
            "example": {
                "label": "Likely AI",
                "ai_probability": 0.81,
                "human_probability": 0.19,
                "confidence": 0.87,
                "confidence_level": "high",
                "word_count": 210,
                "is_transcript": False,
                "signals": {},
                "weights": {},
                "processing_time_ms": 420,
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Health status")
    version: str = Field(default="1.0.0", description="API version")

    class Config:
        """Pydantic configuration."""

        schema_extra = {
            "example": {"status": "healthy", "version": "1.0.0"}
        }


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    status_code: int = Field(..., description="HTTP status code")
    details: dict = Field(default_factory=dict, description="Additional error details")

    class Config:
        """Pydantic configuration."""

        schema_extra = {
            "example": {
                "error": "Invalid input",
                "status_code": 400,
                "details": {},
            }
        }
