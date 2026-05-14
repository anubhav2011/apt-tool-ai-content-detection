# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Navigate to Project
```bash
cd ai_content_detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords
```

### 3. Configure Environment (Optional)
```bash
# For OpenAI analyzer (recommended but optional)
export OPENAI_API_KEY="your-api-key"
export USE_OPENAI=1
```

### 4. Run the Server
```bash
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7864
```

### 5. Test the API
```bash
# In another terminal
curl -X POST http://localhost:7864/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This is a comprehensive analysis of artificial intelligence. Machine learning algorithms facilitate pattern recognition through neural network optimization. The implementation ensures robust functionality across diverse datasets."
  }'
```

## 📖 Access Documentation

- **Swagger UI**: http://localhost:7864/api/docs
- **ReDoc**: http://localhost:7864/api/redoc
- **Health Check**: http://localhost:7864/api/v1/health

## 🐳 Docker Quick Start

```bash
# Build image
docker build -t ai-detection:latest .

# Run container
docker run -p 7864:7864 \
  -e OPENAI_API_KEY=your_key \
  -v $(pwd)/model_cache:/app/model_cache \
  ai-detection:latest

# Or use docker-compose
docker-compose up
```

## 🧪 Run Tests

```bash
pytest tests/
pytest tests/test_api.py -v
pytest tests/test_detection.py -v
```

## 📊 Example Responses

### AI-Generated Text (High Confidence)
```json
{
  "label": "Likely AI",
  "ai_probability": 0.85,
  "human_probability": 0.15,
  "confidence": 0.89,
  "confidence_level": "high",
  "word_count": 150,
  "is_transcript": false
}
```

### Human-Written Text
```json
{
  "label": "Likely Human",
  "ai_probability": 0.28,
  "human_probability": 0.72,
  "confidence": 0.81,
  "confidence_level": "high",
  "word_count": 120,
  "is_transcript": false
}
```

### Spoken Transcript Detected
```json
{
  "label": "Likely AI",
  "ai_probability": 0.82,
  "human_probability": 0.18,
  "confidence": 0.84,
  "confidence_level": "high",
  "word_count": 95,
  "is_transcript": true
}
```

## 🔧 Configuration

Edit `.env` to customize:

```env
# Server
SERVER_PORT=7864
LOG_LEVEL=INFO

# OpenAI (optional)
OPENAI_API_KEY=your_key
USE_OPENAI=1

# Device
DEVICE=auto  # or cuda, cpu

# Text limits
MAX_TEXT_CHARS=8000
MIN_TEXT_CHARS=20
```

## 📦 Project Files

Key files to understand:

| File | Purpose |
|------|---------|
| `main.py` | FastAPI application entry point |
| `v1/services/detection_service.py` | Main orchestration logic |
| `v1/analyzers/*.py` | Individual detector implementations |
| `v1/services/ensemble_service.py` | Scoring combination logic |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container image definition |

## 🐛 Troubleshooting

### Import Errors
```bash
# Make sure you're in the right directory
cd ai_content_detection
python -c "from v1.services import DetectionService; print('OK')"
```

### Out of Memory
```bash
# Use CPU instead of GPU
export DEVICE=cpu
```

### Models Not Downloading
```bash
# Clear cache and restart
rm -rf model_cache
# Server will re-download on start
```

### Port Already in Use
```bash
# Use different port
python -m uvicorn main:app --port 8000
```

## 📚 Learn More

- **Full Documentation**: See `README.md`
- **Implementation Details**: See `IMPLEMENTATION.md`
- **API Reference**: Run server and visit `/api/docs`

## ✨ Key Features

✅ **7 Concurrent Analyzers** - Fast parallel processing  
✅ **Transcript Detection** - Identifies "reading AI aloud" patterns  
✅ **Ensemble Scoring** - Intelligent combination of signals  
✅ **Production Ready** - Docker, error handling, logging  
✅ **Open Source** - MIT License, fully documented  

## 🎯 Next Steps

1. **Test with your own text** via the API
2. **Explore the analyzers** in `v1/analyzers/`
3. **Customize weights** in `v1/core/config.py`
4. **Add more analyzers** following the `BaseAnalyzer` pattern
5. **Deploy to production** using Docker

---

**Ready to detect AI content? Start the server now!** 🚀
