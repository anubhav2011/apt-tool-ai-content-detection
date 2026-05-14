"""
Main FastAPI application.
Entry point for the AI Content Detection API.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from .v1.api import api_router
from .v1.core import setup_middleware, config, get_logger
from .v1.core.exceptions import DetectionException

logger = get_logger(__name__)


# Application lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    # Startup
    logger.info("="*60)
    logger.info("AI Content Detection API starting up")
    logger.info(f"Environment: {config.ENV}")
    logger.info(f"OpenAI enabled: {config.USE_OPENAI}")
    logger.info(f"Server: {config.SERVER_HOST}:{config.SERVER_PORT}")
    logger.info("="*60)

    yield

    # Shutdown
    logger.info("="*60)
    logger.info("AI Content Detection API shutting down")
    logger.info("="*60)


# Create FastAPI application
app = FastAPI(
    title="AI Content Detection API",
    description="Hybrid AI content detection service",
    version="1.0.0",
    openapi_url="/api/openapi.json",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# Setup middleware
setup_middleware(app)


# Exception handlers
@app.exception_handler(DetectionException)
async def detection_exception_handler(request: Request, exc: DetectionException):
    """Handle detection exceptions."""

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.message,
            "status_code": exc.status_code,
            "details": {},
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Handle generic exceptions."""

    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "status_code": 500,
            "details": {"message": str(exc) if config.DEBUG else ""},
        },
    )


# Include versioned routers
app.include_router(api_router, prefix="/api/v1")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint."""

    return {
        "service": "AI Content Detection API",
        "version": "1.0.0",
        "docs": "/api/docs",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=config.DEBUG,
        log_level=config.LOG_LEVEL.lower(),
    )
