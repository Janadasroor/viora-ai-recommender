# Multi-Modal Embedding Service

Production-ready Python service for generating multi-modal embeddings for social media content.

## Features

- **CLIP Visual Embeddings**: Semantic understanding of images (512-dim)
- **Text Embeddings**: Caption + OCR text embeddings (768-dim)
- **OCR Extraction**: Automatic text extraction from images using EasyOCR
- **NSFW Classification**: Content safety classification
- **Content Type Detection**: Automatic classification (meme, aesthetic, mixed)
- **Image-Text Alignment**: Cross-modal similarity scoring
- **Video Support**: Frame extraction and processing
- **Batch Processing**: Efficient handling of multiple files

## Architecture

```
User Upload (Node.js)
    ↓
Python ML Service
    ├─→ CLIP: Visual embeddings (512-dim)
    ├─→ OCR: Text extraction
    ├─→ Text Model: Combined embeddings (768-dim)
    ├─→ Alignment: Image-text similarity
    └─→ Classification: Content type + NSFW
    ↓
Qdrant Vector DB
    - visual_embedding (CLIP)
    - text_embedding (sentence-transformers)
    - metadata (content_type, alignment_score, etc.)
```

## Quick Start

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run service
uvicorn app.main:app --reload --port 8000
```

### Docker

```bash
# Build and run
docker-compose up -d

# Check health
curl http://localhost:8000/health
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Multi-Modal Extraction (Recommended)
```bash
POST /extract-multimodal
Content-Type: multipart/form-data

files: [image files]
caption: "optional caption"
```

### Legacy Endpoints (Backward Compatible)
```bash
POST /extract-features          # Images
POST /extract-features-video    # Videos
POST /extract-features-text     # Text only
POST /extract-ocr               # OCR only
POST /classify-nsfw             # NSFW classification
```

## Models

### CLIP (Visual)
- Model: `openai/clip-vit-base-patch32`
- Output: 512-dimensional vectors
- Use case: Semantic image understanding

### Text Embeddings
- Model: `sentence-transformers/all-mpnet-base-v2`
- Output: 768-dimensional vectors
- Use case: Caption + OCR text understanding

### OCR
- Library: EasyOCR
- Languages: English (extensible)
- Use case: Text extraction from images

### NSFW Classifier
- Model: `JanadaSroor/vit-nsfw-classifier`
- Classes: Safe, Suggestive, Sexual
- Use case: Content moderation

## Configuration

### Environment Variables

```bash
QDRANT_URL=http://localhost:6333          # Qdrant connection
MEDIA_STORAGE_PATH=/path/to/media         # Media file storage
USE_GPU=true                              # GPU acceleration
PORT=8000                                 # Service port
```

### Model Loading

Models are loaded lazily on first use:
- CLIP: Loaded when processing first image
- Text Model: Loaded when processing first text
- OCR: Loaded when extracting first OCR

To preload all models:
```python
from app.model_loader import model_manager

model_manager.load_clip()
model_manager.load_text_model()
model_manager.load_ocr()
```

## Response Format

### Multi-Modal Response

```json
{
  "results": [{
    "filename": "image.jpg",
    "visual_embedding": [512-dim array],
    "text_embedding": [768-dim array],
    "ocr_text": "extracted text from image",
    "ocr_details": {
      "text": "...",
      "word_count": 5,
      "detections": [...],
      "detection_count": 3
    },
    "caption": "user caption",
    "combined_text": "user caption extracted text",
    "alignment_score": 0.85,
    "content_type": "meme",
    "predictions": {
      "safe": 0.95,
      "suggestive": 0.04,
      "sexual": 0.01
    },
    "top_label": "safe",
    "probability": 0.95
  }],
  "count": 1
}
```

## Content Types

- **meme**: Image with text overlay (high OCR confidence)
- **aesthetic**: Visual content without text
- **mixed**: Image with both caption and OCR text
- **text_only**: Text-only posts (not applicable for images)

## Performance

### Benchmarks (CPU)

- Image processing: ~500ms per image
- OCR extraction: ~1-2s per image
- Text embedding: ~50ms per text
- Video (10 frames): ~5-10s per video

### GPU Acceleration

With GPU:
- Image processing: ~100ms per image
- OCR extraction: ~200ms per image
- Overall: 3-5x faster

## Error Handling

The service includes comprehensive error handling:

- **File not found**: Returns error in response
- **Model loading failure**: Logs error, returns 500
- **Processing timeout**: Configurable timeout per request
- **Memory issues**: Graceful degradation

## Monitoring

### Health Endpoint

```bash
GET /health

Response:
{
  "status": "healthy",
  "models_loaded": {
    "clip": true,
    "text": true,
    "ocr": true
  }
}
```

### Logging

Logs are output to stdout:
- INFO: General operations
- WARNING: Non-critical issues
- ERROR: Failures and exceptions

## Development

### Project Structure

```
app/
  ├── main.py              # FastAPI application
  ├── extractor.py         # Multi-modal extraction
  ├── model_loader.py      # Model management
  ├── ocr_extractor.py     # OCR functionality
  ├── text_extractor.py    # Text embeddings
  └── video_frames_extractor.py  # Video processing
scripts/
  └── migrate_embeddings.py  # Migration script
```

### Testing

```bash
# Test OCR
curl -X POST http://localhost:8000/extract-ocr \
  -F "file=@test_image.jpg"

# Test multi-modal
curl -X POST http://localhost:8000/extract-multimodal \
  -F "files=@test_image.jpg" \
  -F "caption=test caption"
```

## Deployment

### Docker

```bash
docker build -t embedding-service .
docker run -p 8000:8000 embedding-service
```

### Kubernetes

See `k8s/` directory for Kubernetes manifests.

### Production Considerations

1. **Resource Limits:**
   - Memory: 4GB minimum
   - CPU: 2+ cores recommended
   - GPU: Optional but recommended

2. **Scaling:**
   - Horizontal scaling supported
   - Stateless design
   - Load balancer compatible

3. **Caching:**
   - Model caching in memory
   - Consider Redis for embedding cache

## Migration

See [MIGRATION_GUIDE.md](./MIGRATION_GUIDE.md) for detailed migration instructions.

## License



## Support

For issues or questions, please open an issue or contact the development team.






## License

This project is open source and available under the [Apache License 2.0](LICENSE).
