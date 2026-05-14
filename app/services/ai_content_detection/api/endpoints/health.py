"""
Health check endpoint.
"""

from fastapi import APIRouter

from ...models import HealthResponse
from ...core.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns the health status of the API.
    """

    logger.debug("Health check requested")
    return HealthResponse(status="healthy", version="1.0.0")
