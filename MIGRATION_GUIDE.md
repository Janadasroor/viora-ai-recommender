# Migration Guide: ViT to Multi-Modal CLIP System

This guide walks you through migrating from the ViT-only embedding system to the new multi-modal CLIP-based system.

## Overview

**Old System:**
- ViT embeddings (768-dim) for visual similarity only
- Single collection in Qdrant
- Limited semantic understanding

**New System:**
- CLIP visual embeddings (512-dim) with semantic understanding
- Text embeddings (768-dim) from captions + OCR
- OCR text extraction from images
- Multi-modal collection with named vectors
- Image-text alignment scoring
- Content type classification

## Prerequisites

1. **Python Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **System Dependencies:**
   - FFmpeg (for video processing)
   - CUDA (optional, for GPU acceleration)

3. **Storage:**
   - Access to media files for regeneration
   - Qdrant database access

## Migration Strategy

### Phase 1: Parallel Running (Recommended)

Run both systems in parallel during migration:

1. **Enable new system for new uploads:**
   ```bash
   # In Node.js .env
   USE_MULTIMODAL_EMBEDDINGS=true
   ```

2. **Keep old system for existing data:**
   - Old collection (`media_embeddings`) remains accessible
   - Feed ranking can query both collections

### Phase 2: Data Migration

Migrate existing embeddings:

```bash
# Dry run first
python scripts/migrate_embeddings.py --dry-run --media-path /path/to/media

# Actual migration (with limit for testing)
python scripts/migrate_embeddings.py --limit 100 --media-path /path/to/media

# Full migration
python scripts/migrate_embeddings.py --media-path /path/to/media
```

**Migration Process:**
1. Reads points from legacy collection
2. Locates media files
3. Regenerates CLIP embeddings
4. Extracts OCR text
5. Generates text embeddings
6. Stores in new multi-modal collection

### Phase 3: Gradual Rollout

1. **Week 1:** 10% of traffic uses new system
2. **Week 2:** 50% of traffic
3. **Week 3:** 100% of traffic
4. **Week 4:** Deprecate old collection (optional)

## Configuration

### Environment Variables

**Python Service:**
```bash
QDRANT_URL=http://localhost:6333
MEDIA_STORAGE_PATH=/path/to/media
USE_GPU=true  # If GPU available
```

**Node.js Service:**
```bash
USE_MULTIMODAL_EMBEDDINGS=true  # Enable new system
EMBEDDING_SERVER_URL=http://localhost:8000
```

### Qdrant Collections

**Legacy Collection:** `media_embeddings`
- Single vector (768-dim)
- Backward compatible

**New Collection:** `media_embeddings_v2`
- Named vectors: `visual` (512-dim), `text` (768-dim)
- Additional metadata: `content_type`, `alignment_score`, `ocr_text`

## API Changes

### New Endpoints

**Multi-modal extraction:**
```bash
POST /extract-multimodal
Content-Type: multipart/form-data

files: [image files]
caption: "optional caption text"
```

**Response:**
```json
{
  "results": [{
    "visual_embedding": [512-dim array],
    "text_embedding": [768-dim array],
    "ocr_text": "extracted text",
    "alignment_score": 0.85,
    "content_type": "meme",
    "predictions": {...},
    "top_label": "safe"
  }]
}
```

### Backward Compatibility

Legacy endpoints still work:
- `/extract-features` - Returns CLIP embedding (for compatibility)
- `/extract-features-video` - Video processing
- `/extract-features-text` - Text embeddings

## Feed Ranking Updates

### New Ranking Signals

1. **Visual Similarity** (30% weight)
   - CLIP visual embedding similarity

2. **Text Similarity** (25% weight)
   - Caption + OCR text embedding similarity

3. **Engagement** (20% weight)
   - Likes, comments, shares

4. **Recency** (15% weight)
   - Time since post creation

5. **Diversity** (10% weight)
   - Content type variety
   - User variety

### Using New Ranking

```typescript
import feedRankingService from './services/FeedRankingService';

// Build user preferences
const preferences = await feedRankingService.buildUserPreferenceVectors(userId);

// Rank posts
const ranked = await feedRankingService.rankPosts(
  candidatePostIds,
  preferences,
  userId,
  safeMode
);
```

## Monitoring & Metrics

### Key Metrics to Track

1. **Embedding Generation:**
   - Success rate
   - Processing time
   - OCR accuracy

2. **Feed Quality:**
   - Click-through rate
   - Engagement rate
   - User satisfaction

3. **Performance:**
   - Qdrant query latency
   - Ranking computation time
   - API response times

### A/B Testing

Compare old vs new system:

```typescript
// Feature flag
const useNewRanking = userId % 100 < 50; // 50% rollout

if (useNewRanking) {
  // Use new multi-modal ranking
} else {
  // Use legacy ranking
}
```

## Troubleshooting

### Common Issues

**1. OCR not extracting text:**
- Check image quality
- Verify EasyOCR model loaded
- Check confidence thresholds

**2. Embedding dimension mismatch:**
- Verify CLIP model version
- Check Qdrant collection configuration

**3. Migration script fails:**
- Verify media file paths
- Check Qdrant connectivity
- Ensure sufficient disk space

### Rollback Plan

If issues occur:

1. **Disable new system:**
   ```bash
   USE_MULTIMODAL_EMBEDDINGS=false
   ```

2. **Revert to legacy endpoints:**
   - Old collection still accessible
   - Feed ranking falls back automatically

3. **Fix issues and retry:**
   - Check logs
   - Verify configuration
   - Re-run migration

## Performance Optimization

### Batch Processing

Process multiple images in parallel:

```python
# Python service handles batching automatically
# Node.js can batch requests
```

### Caching

Cache user preference vectors:

```typescript
// Cache for 1 hour
const cacheKey = `user_prefs_${userId}`;
const cached = await redis.get(cacheKey);
```

### GPU Acceleration

Enable GPU for faster processing:

```bash
USE_GPU=true
```

## Next Steps

1. ✅ Set up new Python service
2. ✅ Configure Qdrant collections
3. ✅ Update Node.js integration
4. ✅ Run migration script
5. ✅ Enable feature flag
6. ✅ Monitor metrics
7. ✅ Gradual rollout
8. ✅ Full migration

## Support

For issues or questions:
- Check logs: `docker logs embedding-service`
- Review Qdrant: `http://localhost:6333/dashboard`
- Test endpoints: `http://localhost:8000/docs`





