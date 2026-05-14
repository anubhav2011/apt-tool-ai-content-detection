"""
AI Content Detection Service Integration Guide
Unified file structure for both Proctoring and AI Content Detection
"""

# PROJECT STRUCTURE OVERVIEW

## Root Entry Point (Shared)

main.py
  - Single unified entry point for both services
  - Initializes both proctoring and AI content detection systems
  - Manages lifespan events (startup/shutdown)
  - Configures middleware and routes

## API Structure

api/v1/
  ├── endpoints/
  │   ├── health.py          # Health check endpoints
  │   ├── proctoring.py      # Proctoring endpoints
  │   ├── reports.py         # Reporting endpoints
  │   └── ai_detection.py    # AI Content Detection endpoints ⭐ NEW
  ├── router.py              # Main router combining all endpoints
  └── __init__.py

## Services Structure

app/services/
  ├── proctoring_service.py  # Existing proctoring service
  ├── proctoring_processing/ # Existing proctoring processing
  └── ai_content_detection/  # NEW - AI Content Detection Service
      ├── __init__.py
      ├── analyzers/         # Detection analyzers
      │   ├── base_analyzer.py
      │   ├── transformer_analyzer.py
      │   ├── perplexity_analyzer.py
      │   ├── grammar_analyzer.py
      │   ├── topic_analyzer.py
      │   ├── style_analyzer.py
      │   ├── spoken_analyzer.py
      │   ├── openai_analyzer.py
      │   └── __init__.py
      ├── services/          # Detection services
      │   ├── detection_service.py
      │   ├── ensemble_service.py
      │   └── __init__.py
      ├── preprocessing/     # Text preprocessing
      │   ├── text_preprocessor.py
      │   └── __init__.py
      ├── models/            # Pydantic models
      │   ├── response_models.py
      │   └── __init__.py
      ├── core/              # Core infrastructure
      │   ├── config.py
      │   ├── exceptions.py
      │   ├── logger.py
      │   ├── middleware.py
      │   ├── constants.py
      │   └── __init__.py
      └── utils/             # Utility functions
          ├── scoring_utils.py
          ├── text_utils.py
          ├── validators.py
          ├── async_utils.py
          └── __init__.py

# KEY INTEGRATION POINTS

## 1. API Endpoints

### Unified Router (api/v1/router.py)
```python
from .endpoints import health, proctoring, reports, ai_detection

api_router = APIRouter()
api_router.include_router(health.router, tags=["Health"])
api_router.include_router(proctoring.router, prefix="/proctoring", tags=["Proctoring"])
api_router.include_router(reports.router, prefix="/reports", tags=["Reports"])
api_router.include_router(ai_detection.router, prefix="/ai-detection", tags=["AI Detection"])
```

### New AI Detection Endpoints
```
POST   /api/v1/ai-detection/detect
       Detect AI-generated content
       
GET    /api/v1/ai-detection/health/ai-detection
       AI detection service health check
```

## 2. Main Application (main.py)

Enhanced lifespan events:
- Startup: Initializes both proctoring and AI content detection models
- Shutdown: Gracefully stops both services

Unified configuration:
- Uses existing logging (app.utils.logger)
- Uses existing CORS middleware
- Combines both service routes under /api/v1

## 3. Service Initialization

AI Content Detection is initialized at startup:
```python
from app.services.ai_content_detection.services.detection_service import DetectionService
detection_service = DetectionService()
```

## 4. Configuration Management

- Proctoring config: app/core/config.py (existing)
- AI Detection config: app/services/ai_content_detection/core/config.py (new)

Both coexist without conflicts:
- Different environment variable namespaces
- Independent logger instances
- Separate model caches

# USAGE EXAMPLES

## Running the Unified Service

```bash
cd /vercel/share/v0-project

# Install dependencies
pip install -r requirements.txt

# Run the unified service
python -m uvicorn main:app --reload --port 8012
```

## API Requests

### Proctoring (Existing)
```bash
curl -X POST http://localhost:8012/api/v1/proctoring/create-proctoring \
  -H "Authorization: Bearer token" \
  -H "Content-Type: application/json" \
  -d '{...}'
```

### AI Content Detection (New)
```bash
curl -X POST http://localhost:8012/api/v1/ai-detection/detect \
  -H "Authorization: Bearer token" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text to analyze..."}'
```

### Health Checks
```bash
# Proctoring health
curl http://localhost:8012/api/v1/health/proctoring

# AI Detection health
curl http://localhost:8012/api/v1/ai-detection/health/ai-detection

# Unified health
curl http://localhost:8012/api/v1/health
```

# FILE LOCATIONS

## Old Structure (Deprecated)
```
ai_content_detection/              # Standalone
  ├── main.py
  ├── v1/
  ├── requirements.txt
  └── ...
```

## New Structure (Active)
```
app/                               # Unified
  ├── main.py                      # Shared entry point
  ├── services/
  │   └── ai_content_detection/    # Integrated service
  └── api/v1/
      └── endpoints/
          └── ai_detection.py      # New endpoint
```

# MIGRATION STATUS

✅ Structure Created
  - ai_content_detection folder structure created in app/services/
  - All analyzer files copied
  - Service files copied
  - Core infrastructure copied

✅ Integration Points
  - New ai_detection endpoint created
  - Router updated to include ai_detection
  - main.py updated to initialize AI detection
  - Lifespan events updated

✅ Ready for Use
  - Single main.py for both services
  - Unified API with versioning
  - Shared middleware and dependencies
  - Independent model caches
  - Graceful error handling

# NEXT STEPS

1. Start the unified service:
   python -m uvicorn main:app --port 8012

2. Access API documentation:
   http://localhost:8012/docs

3. Test AI detection endpoint:
   POST /api/v1/ai-detection/detect

4. Monitor logs for both services:
   - Proctoring logs via app.utils.logger
   - AI Detection logs via app.services.ai_content_detection.core.logger

# DEPENDENCIES

The unified service requires:
- All existing proctoring dependencies (from requirements.txt)
- All AI detection dependencies (added to requirements.txt)

Key packages for AI detection:
- transformers
- torch
- nltk
- openai
- fastapi
- pydantic

# TROUBLESHOOTING

## Import Errors
If you get import errors, ensure:
- app/services/ai_content_detection/__init__.py exists
- All subdirectory __init__.py files exist
- Python path includes project root

## Model Loading Errors
If models fail to load:
- Check disk space for model cache
- Ensure internet connection for model downloads
- Check logs in app/services/ai_content_detection/core/logger.py

## API Endpoint Errors
If endpoints return 404:
- Verify router.py includes ai_detection
- Check that ai_detection.py is in api/v1/endpoints/
- Restart the server

"""
