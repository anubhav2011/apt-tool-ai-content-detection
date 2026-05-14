"""
API router for versioned endpoints.
"""

from fastapi import APIRouter

from .endpoints.detection import router as detection_router
from .endpoints.health import router as health_router

# Create main API router
api_router = APIRouter()

# Include endpoint routers
api_router.include_router(health_router)
api_router.include_router(detection_router)

__all__ = ["api_router"]
