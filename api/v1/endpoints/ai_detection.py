"""
AI Content Detection API endpoints.
Provides endpoints for detecting AI-generated content.
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Optional
import sys
from pathlib import Path

# Add parent directories to path for imports
parent_dir = str(Path(__file__).parent.parent.parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from app.services.ai_content_detection.services.detection_service import DetectionService
from app.utils.logger import debug_logger

router = APIRouter()


class DetectionRequest(BaseModel):
    """Request model for detection endpoint."""
    text: str = Field(..., min_length=20, max_length=8000, description="Text to analyze")
    include_openai: Optional[bool] = Field(default=False, description="Include OpenAI analysis")


class DetectionResponse(BaseModel):
    """Response model for detection endpoint."""
    label: str
    ai_probability: float
    human_probability: float
    confidence: float
    confidence_level: str
    word_count: int
    is_transcript: bool
    signals: dict
    weights: dict
    processing_time_ms: float


@router.post("/detect", response_model=DetectionResponse)
async def detect_ai_content(request: DetectionRequest):
    """
    Detect AI-generated content using ensemble of analyzers.
    
    Args:
        request: Detection request with text to analyze
        
    Returns:
        Detection result with probability scores and confidence
    """
    try:
        detection_service = DetectionService()
        result = await detection_service.detect(
            text=request.text,
            use_openai=request.include_openai
        )
        
        return {
            "label": result.get("label"),
            "ai_probability": result.get("ai_probability"),
            "human_probability": result.get("human_probability"),
            "confidence": result.get("confidence"),
            "confidence_level": result.get("confidence_level"),
            "word_count": result.get("word_count"),
            "is_transcript": result.get("is_transcript"),
            "signals": result.get("signals", {}),
            "weights": result.get("weights", {}),
            "processing_time_ms": result.get("processing_time_ms"),
        }
    except ValueError as e:
        debug_logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        debug_logger.error(f"Detection failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Detection service error")


@router.get("/health/ai-detection")
async def ai_detection_health():
    """
    Health check endpoint for AI detection service.
    
    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "service": "ai-content-detection",
        "version": "1.0.0"
    }
