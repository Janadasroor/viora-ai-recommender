"""
Migration script to convert existing ViT embeddings to CLIP embeddings.
This script:
1. Reads existing embeddings from Qdrant (legacy collection)
2. Regenerates CLIP embeddings for media files
3. Stores in new multi-modal collection
4. Optionally migrates OCR and text embeddings
"""
import os
import sys
import asyncio
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List, Dict, Optional
import json

# Install qdrant-client if needed: pip install qdrant-client

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.extractor import extract_clip_embedding, get_combined_features
from app.model_loader import model_manager

# Configuration
QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333')
LEGACY_COLLECTION = 'media_embeddings'
NEW_COLLECTION = 'media_embeddings_v2'
BATCH_SIZE = 100
MEDIA_STORAGE_PATH = os.getenv('MEDIA_STORAGE_PATH', '/path/to/media/storage')

def get_media_file_path(media_id: str) -> Optional[str]:
    """
    Construct file path for media file.
    """
    possible_paths = [
        f"{MEDIA_STORAGE_PATH}/{media_id}.jpg",
        f"{MEDIA_STORAGE_PATH}/{media_id}.png",
        f"{MEDIA_STORAGE_PATH}/images/{media_id}.jpg",
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    return None

async def migrate_batch(
    client: QdrantClient,
    points: List[Dict],
    dry_run: bool = False
) -> Dict:
    """
    Migrate a batch of points from legacy to new collection.
    """
    migrated = 0
    skipped = 0
    errors = 0

    for point in points:
        try:
            media_id = point.payload.get('original_media_id') or point.id
            
            # Get media file path
            media_path = get_media_file_path(str(media_id))
            
            if not media_path or not os.path.exists(media_path):
                skipped += 1
                continue

            # Extract new embeddings
            features = get_combined_features(media_path)

            if not features or not features.get('visual_embedding'):
                errors += 1
                continue

            # Prepare new point
            vectors = {
                'visual': features['visual_embedding'],
            }

            if features.get('text_embedding'):
                vectors['text'] = features['text_embedding']

            new_payload = {
                **point.payload,
                'embedding_version': 'v2',
                'has_text_embedding': features.get('text_embedding') is not None,
                'content_type': features.get('content_type', 'aesthetic'),
                'alignment_score': features.get('alignment_score', 0),
                'ocr_text': features.get('ocr_text', ''),
                'migrated_from': 'v1',
                'migration_timestamp': point.payload.get('created_at') or 'unknown'
            }

            if not dry_run:
                # Upsert to new collection
                client.upsert(
                    collection_name=NEW_COLLECTION,
                    points=[PointStruct(
                        id=point.id,
                        vector=vectors,
                        payload=new_payload
                    )]
                )

            migrated += 1

        except Exception as e:
            errors += 1

    return {
        'migrated': migrated,
        'skipped': skipped,
        'errors': errors
    }

async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Migrate embeddings from ViT to CLIP')
    parser.add_argument('--dry-run', action='store_true', help='Dry run (no writes)')
    parser.add_argument('--limit', type=int, help='Limit number of points to migrate')
    parser.add_argument('--offset', type=int, default=0, help='Offset for pagination')
    parser.add_argument('--media-path', type=str, help='Path to media storage')
    
    args = parser.parse_args()

    if args.media_path:
        global MEDIA_STORAGE_PATH
        MEDIA_STORAGE_PATH = args.media_path


    # Initialize Qdrant client
    client = QdrantClient(url=QDRANT_URL)

    # Ensure new collection exists
    collections = client.get_collections()
    if not any(c.name == NEW_COLLECTION for c in collections.collections):
        client.create_collection(
            collection_name=NEW_COLLECTION,
            vectors_config={
                'visual': VectorParams(size=512, distance=Distance.COSINE),
                'text': VectorParams(size=768, distance=Distance.COSINE),
            }
        )

    # Load models
    model_manager.load_clip()
    model_manager.load_text_model()
    model_manager.load_ocr()

    # Scroll through legacy collection
    offset = args.offset
    total_migrated = 0
    total_skipped = 0
    total_errors = 0

    while True:
        result = client.scroll(
            collection_name=LEGACY_COLLECTION,
            limit=BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=True
        )

        points = result[0]
        if not points:
            break

        
        stats = await migrate_batch(client, points, dry_run=args.dry_run)
        
        total_migrated += stats['migrated']
        total_skipped += stats['skipped']
        total_errors += stats['errors']

        offset = result[1]  # Next offset
        if args.limit and total_migrated >= args.limit:
            break

        if not offset:
            break


if __name__ == '__main__':
    asyncio.run(main())

