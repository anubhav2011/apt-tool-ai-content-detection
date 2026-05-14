"""
Detection API endpoints.
"""

from fastapi import APIRouter, HTTPException, status

from ...models import DetectionRequest, DetectionResponse, ErrorResponse
from ...services import DetectionService
from ...core.logger import get_logger
from ...core.exceptions import (
    InvalidInputException,
    AnalysisException,
    ProcessingTimeoutException,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/detect", tags=["detection"])

# Initialize service
detection_service = DetectionService()


@router.post(
    "",
    response_model=DetectionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
        504: {"model": ErrorResponse, "description": "Processing timeout"},
    },
)
async def detect_text(request: DetectionRequest) -> DetectionResponse:
    """
    Detect AI-generated content in the provided text.

    Analyzes the text using multiple analyzers:
    - RoBERTa transformer classification
    - Perplexity scoring
    - Grammar and syntax analysis
    - Topic and keyword analysis
    - Writing style analysis
    - Spoken transcript detection
    - OpenAI linguistic analysis (if enabled)

    Returns probabilities and confidence scores for AI vs human content.
    """

    try:
        logger.info(f"Detection request received | length={len(request.text)}")

        # Run detection
        result = await detection_service.detect(
            text=request.text,
            timeout=60,
            return_details=True,
        )

        # Build response
        response = DetectionResponse(
            label=result["label"],
            ai_probability=result["ai_probability"],
            human_probability=result["human_probability"],
            confidence=result["confidence"],
            confidence_level=result["confidence_level"],
            word_count=result["word_count"],
            is_transcript=result["is_transcript"],
            signals=result.get("signals", {}),
            weights=result.get("weights", {}),
            processing_time_ms=result["processing_time_ms"],
        )

        logger.info(f"Detection response sent | label={response.label}")
        return response

    except InvalidInputException as e:
        logger.warning(f"Invalid input: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )

    except ProcessingTimeoutException as e:
        logger.error(f"Processing timeout: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=e.message,
        )

    except AnalysisException as e:
        logger.error(f"Analysis error: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=e.message,
        )

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during analysis",
        )
