# Quick Reference: Unified System

## Single Entry Point

```bash
# Everything starts here
cd /vercel/share/v0-project
python main.py
# Server: http://localhost:8012
```

---

## API Endpoints

### Proctoring
```
POST   /api/v1/proctoring/start           Start session
POST   /api/v1/proctoring/submit-frame    Submit video frame
POST   /api/v1/proctoring/stop            Stop session
GET    /api/v1/proctoring/status          Get session status
```

### AI Content Detection
```
POST   /api/v1/ai-detection/detect        Detect AI content
GET    /api/v1/ai-detection/health        AI Detection health
```

### Health Check
```
GET    /api/v1/health                     System health
```

---

## File Locations

### Proctoring Service
- Endpoints: `app/api/v1/endpoints/proctoring.py`
- Service: `app/services/proctoring/`
- Models: `app/models/proctoring.py`

### AI Detection Service
- Endpoints: `app/api/v1/endpoints/ai_detection.py` ✓ NEW
- Service: `app/services/ai_content_detection/services/detection_service.py`
- Analyzers: `app/services/ai_content_detection/analyzers/`

### Shared Infrastructure
- Main app: `main.py`
- Router: `api/v1/router.py`
- Config: `app/core/config.py`
- Logger: `app/utils/logger.py`

---

## Testing AI Detection

### Using cURL
```bash
curl -X POST http://localhost:8012/api/v1/ai-detection/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text to analyze here"}'
```

### Response
```json
{
  "label": "Likely AI",
  "ai_probability": 0.82,
  "human_probability": 0.18,
  "confidence": 0.89,
  "confidence_level": "high",
  "word_count": 150,
  "is_transcript": false,
  "signals": {...},
  "processing_time_ms": 320
}
```

---

## Configuration

### Environment Variables
```bash
# Shared
APP_HOST=0.0.0.0
APP_PORT=8012
LOG_LEVEL=INFO
DEBUG=false

# AI Detection
OPENAI_API_KEY=your_key
USE_OPENAI=true
DEVICE=auto  # or 'cuda', 'cpu'
```

---

## Analyzer Configuration

File: `app/services/ai_content_detection/core/config.py`

### Weights (how much each analyzer influences the result)
```python
ENSEMBLE_WEIGHTS = {
    "transformer": 0.35,      # Primary
    "perplexity": 0.20,       # Language model
    "grammar": 0.12,          # Formal language
    "topic": 0.10,            # Keywords
    "style": 0.10,            # Writing style
    "spoken": 0.08,           # Transcript detection
    "openai": 0.05,           # LLM analysis
}
```

### Thresholds
```python
AI_THRESHOLD = 0.50          # AI probability >= this = "Likely AI"
HUMAN_THRESHOLD = 0.45       # Human probability >= this = "Likely Human"
CONFIDENCE_THRESHOLD = 0.75  # Confidence >= this = "High"
```

---

## Architecture Layers

```
┌─────────────────────────────────────────────────────────┐
│ main.py (Single Entry Point)                            │
├─────────────────────────────────────────────────────────┤
│ FastAPI Application                                     │
├─────────────────────────────────────────────────────────┤
│ Middleware Stack (CORS, Auth, Logging, Timing)         │
├─────────────────────────────────────────────────────────┤
│ API Router (/api/v1)                                    │
├──────────────────────┬──────────────────────────────────┤
│ Proctoring           │ AI Detection                     │
├──────────────────────┼──────────────────────────────────┤
│ Endpoints:           │ Endpoints:                       │
│ - /proctoring/*      │ - /ai-detection/*                │
├──────────────────────┼──────────────────────────────────┤
│ Service:             │ Service:                         │
│ - VideoAnalysis      │ - DetectionService               │
│ - EventLogging       │ - EnsembleService                │
├──────────────────────┼──────────────────────────────────┤
│ Database             │ Models (Hugging Face)            │
│ (SQLAlchemy)         │ (Transformer, NLTK, etc)        │
└──────────────────────┴──────────────────────────────────┘
```

---

## Docker Deployment

### Build
```bash
docker build -t apt-tool:latest .
```

### Run
```bash
docker run -p 8012:8012 \
  -e OPENAI_API_KEY=your_key \
  apt-tool:latest
```

### Compose
```bash
docker-compose up
```

---

## Common Tasks

### Add New Analyzer
1. Create file: `app/services/ai_content_detection/analyzers/my_analyzer.py`
2. Inherit from `BaseAnalyzer`
3. Implement `analyze()` method
4. Register in `EnsembleService.register_analyzer()`

### Add New Proctoring Feature
1. Create endpoint in `app/api/v1/endpoints/proctoring.py`
2. Add service logic in `app/services/proctoring/`
3. Already auto-included in router

### Change AI Detection Weights
Edit: `app/services/ai_content_detection/core/config.py`
Change: `ENSEMBLE_WEIGHTS` dict

### Enable/Disable OpenAI
```bash
USE_OPENAI=true   # Enable
USE_OPENAI=false  # Disable
```

---

## Performance Tips

### Speed Up AI Detection
- Disable OpenAI: `USE_OPENAI=false`
- Use CPU-only: `DEVICE=cpu`
- Reduce text length: `MAX_TEXT_CHARS=1000`

### Reduce Memory
- Use smaller models in config
- Disable unused analyzers
- Run on GPU: `DEVICE=cuda`

### Improve Proctoring
- Increase frame drop rate: `FRAME_DROP_RATE=2`
- Reduce target FPS: `TARGET_FPS=15`
- Lower max frame size: `MAX_FRAME_DIMENSION=360`

---

## Monitoring

### Health Check Both Services
```bash
curl http://localhost:8012/api/v1/health
```

### View Logs
```bash
tail -f debug_logs.txt
```

### Check Memory Usage
```bash
ps aux | grep python
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| AI Detection endpoint not found | Check router import in `api/v1/router.py` |
| Models not loading | Check `DEVICE` and `MAX_MEMORY` settings |
| High latency | Disable OpenAI or use GPU |
| Database errors | Check `DATABASE_URL` in `.env` |
| CORS errors | Check `allow_origins` in `main.py` |

---

## File Structure at a Glance

```
Project Root
├── main.py                              # Entry point (both services)
├── api/v1/
│   ├── endpoints/
│   │   ├── ai_detection.py             # ✓ NEW
│   │   ├── proctoring.py
│   │   ├── reports.py
│   │   └── health.py
│   └── router.py                        # ✓ UPDATED
│
├── app/services/
│   ├── proctoring/                     # Existing
│   └── ai_content_detection/           # ✓ NEW (33 files)
│       ├── analyzers/                  # 8 detectors
│       ├── services/
│       ├── preprocessing/
│       ├── core/
│       ├── models/
│       └── utils/
│
└── Documentation/
    ├── UNIFIED_ARCHITECTURE.md         # Full architecture
    ├── AI_CONTENT_DETECTION_INTEGRATION.txt
    └── This file (QUICK_REFERENCE.md)
```

---

## Next Steps

1. Run: `python main.py`
2. Test Proctoring: Submit video frames
3. Test AI Detection: POST text to `/api/v1/ai-detection/detect`
4. Monitor: Check `debug_logs.txt`
5. Deploy: Use Docker Compose

---

## Documentation Links

- Full Architecture: `UNIFIED_ARCHITECTURE.md`
- AI Detection Details: `AI_CONTENT_DETECTION_INTEGRATION.txt`
- Integration Details: `UNIFIED_STRUCTURE.md`
- API Docs (live): http://localhost:8012/docs (when running)
