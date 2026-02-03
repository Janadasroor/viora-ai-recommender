# Multi-Modal Embedding System Architecture

## System Overview

This document describes the complete architecture of the multi-modal semantic feed ranking system.

## High-Level Architecture

```
┌─────────────────┐
│   Node.js API   │
│  (viora-server) │
└────────┬────────┘
         │
         │ HTTP/REST
         │
┌────────▼────────────────────────┐
│   Python ML Service              │
│   (embedding_sys)                │
│                                  │
│  ┌──────────┐  ┌──────────┐     │
│  │   CLIP   │  │   OCR    │     │
│  │  (512)   │  │ EasyOCR  │     │
│  └────┬─────┘  └────┬─────┘     │
│       │             │            │
│       └─────┬───────┘            │
│             │                    │
│       ┌─────▼─────┐              │
│       │   Text    │              │
│       │ Embedding │              │
│       │   (768)   │              │
│       └───────────┘              │
└────────┬────────────────────────┘
         │
         │ Store Embeddings
         │
┌────────▼────────┐
│     Qdrant      │
│  Vector Database│
│                 │
│  Collection v2: │
│  - visual (512) │
│  - text (768)   │
└─────────────────┘
```

## Component Details

### 1. Python ML Service

**Purpose:** Generate multi-modal embeddings from media files

**Key Components:**

- **Model Loader (`model_loader.py`):**
  - Manages CLIP, text, and OCR models
  - Lazy loading for efficiency
  - GPU support

- **Extractor (`extractor.py`):**
  - CLIP visual embeddings
  - OCR text extraction
  - Text embeddings (caption + OCR)
  - Image-text alignment
  - Content type classification
  - NSFW classification

- **OCR Extractor (`ocr_extractor.py`):**
  - EasyOCR integration
  - Text extraction with confidence scores
  - Bounding box information

- **Main API (`main.py`):**
  - FastAPI application
  - REST endpoints
  - Batch processing support

**Models Used:**

1. **CLIP (Visual):**
   - Model: `openai/clip-vit-base-patch32`
   - Output: 512-dimensional vectors
   - Purpose: Semantic image understanding

2. **Text Embeddings:**
   - Model: `sentence-transformers/all-mpnet-base-v2`
   - Output: 768-dimensional vectors
   - Purpose: Text understanding (captions + OCR)

3. **OCR:**
   - Library: EasyOCR
   - Languages: English (extensible)
   - Purpose: Extract text from images

4. **NSFW Classifier:**
   - Model: `JanadaSroor/vit-nsfw-classifier`
   - Classes: Safe, Suggestive, Sexual
   - Purpose: Content moderation

### 2. Node.js Integration

**Services Updated:**

1. **VectorEmbeddingService:**
   - `generateMultiModalEmbedding()` - New multi-modal endpoint
   - `generateImageEmbedding()` - Legacy (backward compatible)
   - `generateVideoEmbedding()` - Video support
   - `generateTextEmbedding()` - Text-only

2. **QdrantService:**
   - `upsertMultimodalVector()` - Store multi-modal embeddings
   - `searchSimilarMediaVisual()` - Visual search
   - `searchSimilarMediaText()` - Text search
   - `searchSimilarMediaHybrid()` - Combined search
   - `getMultimodalVectors()` - Retrieve both vectors

3. **FeedRankingService (New):**
   - `buildUserPreferenceVectors()` - Multi-modal user preferences
   - `rankPosts()` - Multi-signal ranking algorithm

4. **mediaWorker:**
   - Feature flag: `USE_MULTIMODAL_EMBEDDINGS`
   - Automatic endpoint selection
   - Backward compatible

### 3. Qdrant Schema

**Collection: `media_embeddings_v2`**

```typescript
{
  vectors: {
    visual: {
      size: 512,
      distance: 'Cosine'
    },
    text: {
      size: 768,
      distance: 'Cosine'
    }
  },
  payload: {
    original_media_id: number,
    type: 'image' | 'video',
    content_type: 'meme' | 'aesthetic' | 'mixed',
    alignment_score: number,
    ocr_text: string,
    caption: string,
    nsfw: {
      top_label: string,
      probability: number
    },
    embedding_version: 'v2'
  }
}
```

**Indexes:**
- `nsfw.top_label` (keyword)
- `type` (keyword)
- `content_type` (keyword)
- `userId` (integer)
- `embedding_version` (keyword)

### 4. Feed Ranking Algorithm

**Multi-Signal Scoring:**

```typescript
totalScore = 
  visualSimilarity * 0.3 +      // CLIP embedding similarity
  textSimilarity * 0.25 +       // Text embedding similarity
  engagementScore * 0.2 +       // Likes + comments
  recencyScore * 0.15 +         // Time decay
  diversityScore * 0.1          // Content/user variety
```

**Signal Details:**

1. **Visual Similarity (30%):**
   - Cosine similarity between CLIP embeddings
   - User preference vector vs candidate post
   - Semantic understanding, not pixel-level

2. **Text Similarity (25%):**
   - Cosine similarity between text embeddings
   - Caption + OCR text matching
   - Cross-modal alignment

3. **Engagement (20%):**
   - Normalized likes + comments
   - Sigmoid function: `1 / (1 + exp(-engagement / 10))`
   - Prevents over-weighting viral content

4. **Recency (15%):**
   - Exponential decay: `exp(-hoursAgo / 24)`
   - Half-life: 24 hours
   - Balances freshness vs quality

5. **Diversity (10%):**
   - Content type variety (meme, aesthetic, mixed)
   - User variety (avoid echo chambers)
   - Penalizes repeated content types/users

## Data Flow

### Upload Flow

```
1. User uploads image/video
   ↓
2. Node.js mediaWorker processes file
   ↓
3. Calls Python service: POST /extract-multimodal
   ↓
4. Python service:
   - Extracts CLIP visual embedding
   - Extracts OCR text
   - Generates text embedding (caption + OCR)
   - Calculates alignment score
   - Classifies content type
   - Classifies NSFW
   ↓
5. Node.js stores in Qdrant:
   - visual_embedding (512-dim)
   - text_embedding (768-dim)
   - metadata (content_type, alignment_score, etc.)
   ↓
6. Media ready for feed ranking
```

### Feed Ranking Flow

```
1. User requests feed
   ↓
2. Build user preference vectors:
   - Get user's liked posts
   - Retrieve embeddings from Qdrant
   - Average visual embeddings → user_visual_pref
   - Average text embeddings → user_text_pref
   ↓
3. Search Qdrant for candidates:
   - Visual similarity search
   - Text similarity search
   - Hybrid search (optional)
   ↓
4. Rank candidates:
   - Calculate multi-signal scores
   - Apply diversity penalties
   - Sort by total score
   ↓
5. Return ranked feed
```

## Content Type Classification

**Logic:**

```python
if has_ocr_text and has_caption:
    return "mixed"
elif has_ocr_text:
    return "meme"  # Text overlay suggests meme
elif has_caption:
    if alignment_score > 0.3:
        return "mixed"  # High alignment = related content
    else:
        return "aesthetic"  # Low alignment = aesthetic with caption
else:
    return "aesthetic"  # No text = pure aesthetic
```

## Performance Characteristics

### Embedding Generation

| Operation | CPU Time | GPU Time |
|-----------|----------|----------|
| CLIP embedding | ~500ms | ~100ms |
| OCR extraction | ~1-2s | ~200ms |
| Text embedding | ~50ms | ~20ms |
| Full pipeline | ~2-3s | ~400ms |

### Feed Ranking

| Operation | Time |
|-----------|------|
| User preference building | ~200-500ms |
| Qdrant search (100 candidates) | ~100-200ms |
| Ranking computation | ~50-100ms |
| Total feed generation | ~2-3s |

### Scalability

- **Horizontal Scaling:** Stateless design, multiple instances
- **Caching:** User preferences cached (1 hour TTL)
- **Batch Processing:** Multiple images processed in parallel
- **GPU Acceleration:** 3-5x speedup with GPU

## Security & Safety

### NSFW Classification

- Three-tier classification: Safe, Suggestive, Sexual
- Configurable safe mode levels:
  - Level 0: Only Safe
  - Level 1: Safe + Suggestive
  - Level 2: All content

### Content Moderation

- Automatic NSFW detection
- Alignment score for content-text mismatch detection
- Content type classification for filtering

## Monitoring & Observability

### Metrics to Track

1. **Embedding Generation:**
   - Success rate
   - Processing time
   - OCR accuracy

2. **Feed Quality:**
   - Click-through rate
   - Engagement rate
   - User satisfaction scores

3. **Performance:**
   - Qdrant query latency
   - Ranking computation time
   - API response times

### Health Checks

- Python service: `GET /health`
- Model loading status
- Qdrant connectivity

## Migration Strategy

### Phase 1: Parallel Running
- New uploads → New system
- Existing posts → Old system
- Both collections accessible

### Phase 2: Data Migration
- Migrate existing embeddings
- Regenerate CLIP embeddings
- Extract OCR for old posts

### Phase 3: Gradual Rollout
- 10% → 50% → 100% traffic
- A/B testing
- Monitor metrics

### Phase 4: Full Migration
- All traffic on new system
- Optional: Deprecate old collection

## Future Enhancements

1. **BLIP-2 Integration:**
   - Auto-captioning for aesthetic images
   - Better content understanding

2. **Advanced Ranking:**
   - Learning-to-rank models
   - User-specific weight tuning
   - Real-time adaptation

3. **Multi-Language Support:**
   - Extended OCR languages
   - Cross-language matching

4. **Video Understanding:**
   - Temporal embeddings
   - Scene understanding
   - Action recognition

## References

- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Sentence Transformers](https://www.sbert.net/)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)

