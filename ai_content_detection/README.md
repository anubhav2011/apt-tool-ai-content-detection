# AI Content Detection API

A production-ready hybrid AI content detection service that identifies AI-generated, human-written, and mixed content using a sophisticated ensemble of NLP and ML techniques.

## Features

### Core Detection Capabilities
- **RoBERTa Transformer Classification**: Primary AI detection using state-of-the-art transformer models
- **Perplexity Scoring**: Language model-based analysis for detecting unnatural patterns
- **Grammar & Syntax Analysis**: Detects formal patterns typical of AI writing
- **Topic & Keyword Analysis**: Identifies repetitive patterns and topic consistency
- **Writing Style Analysis**: Analyzes uniformity in word/sentence lengths and transitions
- **Spoken Transcript Detection**: Identifies transcripts of people reading AI content aloud
- **OpenAI LLM Analysis**: Optional advanced linguistic analysis (requires API key)

### Technical Features
- **Async-First Architecture**: Concurrent analyzer execution for minimal latency
- **Modular Design**: Clean separation of concerns with reusable components
- **Versioned API**: Structured v1 API with room for future versions
- **Enterprise Logging**: Structured logging for production monitoring
- **Docker Support**: Production-ready containerization
- **Configurable Weights**: Adjustable ensemble weights and thresholds
- **Transcript-Aware**: Dynamic weight adjustment for detected transcripts

## Architecture

```
API Request
    ↓
Text Preprocessing & Validation
    ↓
Transcript Detection
    ↓
Parallel Analyzer Execution
├── Transformer (35%)
├── Perplexity (20%)
├── Grammar (12%)
├── Topic (10%)
├── Style (10%)
├── Spoken (8%)
└── OpenAI (5%)
    ↓
Ensemble Service (weighted scoring + override rules)
    ↓
Threshold Classification
    ↓
JSON API Response
```

## Project Structure

```
ai_content_detection/
├── v1/
│   ├── api/
│   │   ├── endpoints/
│   │   │   ├── detection.py     # Detection endpoint
│   │   │   └── health.py        # Health check
│   │   └── router.py            # API router
│   │
│   ├── analyzers/               # All detector implementations
│   │   ├── base_analyzer.py
│   │   ├── transformer_analyzer.py
│   │   ├── perplexity_analyzer.py
│   │   ├── grammar_analyzer.py
│   │   ├── topic_analyzer.py
│   │   ├── style_analyzer.py
│   │   ├── spoken_analyzer.py
│   │   └── openai_analyzer.py
│   │
│   ├── services/                # Orchestration
│   │   ├── detection_service.py # Main pipeline
│   │   └── ensemble_service.py  # Scoring & combination
│   │
│   ├── core/                    # Infrastructure
│   │   ├── config.py
│   │   ├── logger.py
│   │   ├── middleware.py
│   │   ├── constants.py
│   │   └── exceptions.py
│   │
│   ├── preprocessing/
│   │   └── text_preprocessor.py # Text normalization
│   │
│   ├── models/
│   │   └── response_models.py   # Pydantic schemas
│   │
│   └── utils/                   # Utilities
│       ├── scoring_utils.py
│       ├── text_utils.py
│       ├── validators.py
│       └── async_utils.py
│
├── main.py                      # FastAPI application
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
├── pyproject.toml
└── tests/
    ├── test_api.py
    └── test_detection.py
```

## API Documentation

### Health Check
```bash
GET /api/v1/health

Response:
{
  "status": "healthy",
  "version": "1.0.0"
}
```

### Text Detection
```bash
POST /api/v1/detect

Request:
{
  "text": "Your text to analyze..."
}

Response:
{
  "label": "Likely AI",
  "ai_probability": 0.81,
  "human_probability": 0.19,
  "confidence": 0.87,
  "confidence_level": "high",
  "word_count": 210,
  "is_transcript": false,
  "signals": {
    "transformer": 0.85,
    "perplexity": 0.78,
    "grammar": 0.72,
    "topic": 0.68,
    "style": 0.75,
    "spoken": 0.25,
    "openai": 0.82
  },
  "weights": {
    "transformer": 0.35,
    "perplexity": 0.20,
    "grammar": 0.12,
    "topic": 0.10,
    "style": 0.10,
    "spoken": 0.08,
    "openai": 0.05
  },
  "processing_time_ms": 420
}
```

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/ai-content-detection.git
cd ai-content-detection
```

### 2. Install Dependencies
```bash
pip install -r ai_content_detection/requirements.txt
```

### 3. Download NLTK Data
```bash
python -m nltk.downloader punkt punkt_tab stopwords
```

### 4. Configure Environment
```bash
cd ai_content_detection
cp .env.example .env
# Edit .env with your OpenAI API key (optional)
```

## Running the Application

### Local Development
```bash
cd ai_content_detection
python -m uvicorn main:app --reload --host 0.0.0.0 --port 7864
```

### Docker
```bash
cd ai_content_detection
docker build -t ai-detection:latest .
docker run -p 7864:7864 -e OPENAI_API_KEY=your_key ai-detection:latest
```

### Docker Compose
```bash
cd ai_content_detection
docker-compose up
```

## Configuration

Environment variables (see `.env`):

```env
# Environment
ENV=development

# Server
SERVER_HOST=0.0.0.0
SERVER_PORT=7864

# Logging
LOG_LEVEL=INFO

# OpenAI (optional)
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
USE_OPENAI=1

# Device selection
DEVICE=auto  # auto, cuda, cpu

# Text constraints
MAX_TEXT_CHARS=8000
MIN_TEXT_CHARS=20

# Model cache
BASE_DIR=./model_cache
```

## Usage Examples

### Python Client
```python
import asyncio
from ai_content_detection.v1.services import DetectionService

async def detect_text(text):
    service = DetectionService()
    result = await service.detect(text)
    print(f"Label: {result['label']}")
    print(f"AI Probability: {result['ai_probability']:.2%}")
    return result

# Run detection
result = asyncio.run(detect_text("Your text here"))
```

### cURL
```bash
curl -X POST http://localhost:7864/api/v1/detect \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your text to analyze here..."
  }'
```

### Python Requests
```python
import requests

response = requests.post(
    "http://localhost:7864/api/v1/detect",
    json={"text": "Your text to analyze here..."}
)

result = response.json()
print(f"Label: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Testing

### Run All Tests
```bash
cd ai_content_detection
pytest tests/
```

### Run Specific Test Suite
```bash
pytest tests/test_api.py
pytest tests/test_detection.py
```

### Run with Coverage
```bash
pytest tests/ --cov=ai_content_detection --cov-report=html
```

## Performance

Typical response times:
- **Fast mode** (no OpenAI): 200-400ms
- **Full mode** (with OpenAI): 800-1200ms
- **Parallel execution**: ~8-10 concurrent analyzers

GPU acceleration available with CUDA-enabled PyTorch.

## Model Information

### Primary Classifier
- **Model**: fakespot-ai/roberta-base-ai-text-detection-v1
- **Type**: RoBERTa transformer
- **Purpose**: Primary AI detection

### Backup Classifier
- **Model**: openai-community/roberta-base-openai-detector
- **Type**: RoBERTa transformer
- **Purpose**: Fallback if primary unavailable

### Perplexity Model
- **Model**: Qwen/Qwen2.5-0.5B
- **Type**: Causal language model
- **Purpose**: Perplexity scoring

## Advanced Features

### Transcript Detection
Automatically detects and weights spoken transcripts of AI content differently. Indicators include:
- Speech disfluencies (um, uh, like, you know)
- Collision of formal AI vocabulary with spoken patterns
- STT artifacts (missing punctuation, capitalization errors)

### Dynamic Weighting
Weights automatically adjust based on transcript detection:
- Spoken weight increases for transcripts
- Transformer weight decreases for transcripts  
- OpenAI weight increases for transcripts

### Override Rules
- Hard ceiling/floor based on transformer confidence
- Transcript boost for high spoken scores
- Neutral signal suppression

## Troubleshooting

### Model Loading Issues
```bash
# Clear model cache and re-download
rm -rf ai_content_detection/model_cache
# Restart application to re-download models
```

### Out of Memory
- Use CPU instead of GPU: `DEVICE=cpu`
- Reduce batch size
- Use smaller model variants

### Timeout Issues
- Increase timeout: `-e ANALYZER_TIMEOUT=60`
- Run on GPU if available
- Check system resources

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{ai_detection_2024,
  title={AI Content Detection API},
  author={AI Detection Team},
  year={2024},
  url={https://github.com/yourusername/ai-content-detection}
}
```

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check existing issues for solutions
- Review API documentation at `/api/docs`

## Roadmap

- [ ] Batch processing endpoint
- [ ] Fine-tuned models for specific domains
- [ ] Real-time streaming analysis
- [ ] Multi-language support
- [ ] Confidence calibration
- [ ] Custom model support
