# uvicorn app.main:app --reload

from .video_frames_extractor import extract_frames_ffmpeg
from .similarity_calculator import calculate_similarity
from fastapi import FastAPI, HTTPException, File, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from .extractor import (
    get_combined_features,
    extract_clip_embedding,
    extract_text_embedding,
    classify_nsfw
)
from .ocr_extractor import extract_text_from_image, extract_text_from_image_detailed
from .text_extractor import text_extractor
from .model_loader import model_manager
from .audio_generator import generate_tone
from typing import List, Optional
import os
import json
import uuid
import numpy as np
from pydantic import BaseModel
import traceback
from .helpers.convert_numpy import convert_numpy_types

class TextRequest(BaseModel):
    text: str

class ToneRequest(BaseModel):
    prompt: str
    duration: int = 2

class TextCompareRequest(BaseModel):
    text1: str
    text2: str

class MultiModalRequest(BaseModel):
    caption: Optional[str] = None

UPLOAD_DIR = "./uploads"
EMBEDDINGS_DIR = "./embeddings"
GENERATED_AUDIO_DIR = "./generated_audio"
app = FastAPI(title="Multi-Modal Embedding Service", version="2.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(GENERATED_AUDIO_DIR, exist_ok=True)

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle all unhandled exceptions"""
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "path": str(request.url)
        }
    )

@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": {
            "clip": model_manager._clip_loaded,
            "text": model_manager._text_loaded,
            "ocr": model_manager._ocr_loaded,
            "music": model_manager._music_loaded
        }
    }

@app.post("/generate-tone")
async def generate_tone_endpoint(request: ToneRequest):
    """
    Generate a tone/sound effect from text prompt.
    Returns the audio file directly.
    """
    try:
        result = generate_tone(request.prompt, request.duration)
        if result["success"]:
            return FileResponse(
                path=result["filepath"], 
                filename=result["filename"],
                media_type="audio/wav"
            )
        else:
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-features")
async def extract_feature(files: List[UploadFile] = File(...), caption: Optional[str] = None):
    """
    Legacy endpoint for backward compatibility.
    Extracts CLIP visual embeddings (replaces ViT).
    For full multi-modal features, use /extract-multimodal.
    """
    results = []
    
    # Validate file count
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files allowed per request")
    
    for file in files:
        temp_id = str(uuid.uuid4())
        img_path = f"{UPLOAD_DIR}/{temp_id}_{file.filename}"
        
        try:
            # Validate file size (max 50MB)
            content = await file.read()
            file_size_mb = len(content) / (1024 * 1024)
            if file_size_mb > 50:
                results.append({
                    "filename": file.filename,
                    "error": f"File too large: {file_size_mb:.2f}MB. Maximum size: 50MB"
                })
                continue
            
            # Save file
            with open(img_path, "wb") as f:
                f.write(content)
            
            # Validate file exists
            if not os.path.exists(img_path):
                results.append({
                    "filename": file.filename,
                    "error": "Failed to save file"
                })
                continue
            
            # Extract CLIP visual embedding
            try:
                visual_embedding = extract_clip_embedding(img_path)

                if visual_embedding is None or len(visual_embedding) == 0:
                    results.append({
                        "filename": file.filename,
                        "error": "Failed to extract embedding"
                    })
                    continue

                # Convert numpy array to list for JSON serialization
                embedding_list = visual_embedding.tolist() if hasattr(visual_embedding, 'tolist') else visual_embedding

                # NSFW classification
                nsfw_result = classify_nsfw(img_path)

                # Save embedding to file (for debugging)
                try:
                    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
                    with open(f"{EMBEDDINGS_DIR}/{file.filename}_embedding.json", "w") as f:
                        f.write(json.dumps(embedding_list))
                except Exception as save_error:

                results.append({
                    "filename": file.filename,
                    "embedding": embedding_list,  # 512-dim CLIP embedding
                    **nsfw_result
                })
            except Exception as extraction_error:
                traceback.print_exc()
                results.append({
                    "filename": file.filename,
                    "error": f"Feature extraction failed: {str(extraction_error)}"
                })
        except Exception as e:
            traceback.print_exc()
            results.append({
                "filename": file.filename if hasattr(file, 'filename') else 'unknown',
                "error": f"Processing failed: {str(e)}"
            })
        finally:
            # Cleanup
            try:
                if os.path.exists(img_path):
                    os.remove(img_path)
            except Exception as cleanup_error:
    
    return {
        "results": results,
        "count": len(results)
    }

@app.post("/extract-multimodal")
async def extract_multimodal(
    files: List[UploadFile] = File(...),
    caption: Optional[str] = None
):
    """
    New multi-modal endpoint that extracts:
    - CLIP visual embedding (512-dim)
    - OCR text from image
    - Combined text embedding (caption + OCR, 768-dim)
    - Image-text alignment score
    - Content type classification
    - NSFW classification
    """
    results = []
    
    # Validate file count
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files allowed per request")
    
    for file in files:
        temp_id = str(uuid.uuid4())
        img_path = f"{UPLOAD_DIR}/{temp_id}_{file.filename}"
        
        try:
            # Validate file size (max 50MB)
            content = await file.read()
            file_size_mb = len(content) / (1024 * 1024)
            if file_size_mb > 50:
                results.append({
                    "filename": file.filename,
                    "error": f"File too large: {file_size_mb:.2f}MB. Maximum size: 50MB"
                })
                continue
            
            # Save file
            with open(img_path, "wb") as f:
                f.write(content)
            
            # Validate file exists and is readable
            if not os.path.exists(img_path):
                results.append({
                    "filename": file.filename,
                    "error": "Failed to save file"
                })
                continue
            
            # Extract all features with error handling
            try:
                features = get_combined_features(img_path, caption)
                
                # Validate required fields
                if not features or "visual_embedding" not in features:
                    results.append({
                        "filename": file.filename,
                        "error": "Failed to extract visual embedding"
                    })
                    continue
                
                # Ensure all numpy arrays are converted to lists
                visual_emb = features.get("visual_embedding", [])
                vision_emb = features.get("vision_embedding", [])  # ViT vision
                text_emb = features.get("text_embedding")
                
                result_item = {
                    "filename": file.filename,
                    "visual_embedding": visual_emb,
                    "vision_embedding": vision_emb,
                    "text_embedding": text_emb,
                    "ocr_text": features.get("ocr_text", ""),
                    "ocr_details": convert_numpy_types(features.get("ocr_details", {})),
                    "caption": features.get("caption", ""),
                    "combined_text": features.get("combined_text", ""),
                    "alignment_score": float(features.get("alignment_score", 0.0)),
                    "content_type": features.get("content_type", "aesthetic"),
                    **convert_numpy_types(features.get("nsfw", {}))
                }
                results.append(result_item)
            except Exception as feature_error:
                traceback.print_exc()
                results.append({
                    "filename": file.filename,
                    "error": f"Feature extraction failed: {str(feature_error)}"
                })
        except Exception as e:
            traceback.print_exc()
            results.append({
                "filename": file.filename if hasattr(file, 'filename') else 'unknown',
                "error": f"Processing failed: {str(e)}"
            })
        finally:
            # Cleanup
            try:
                if os.path.exists(img_path):
                    os.remove(img_path)
            except Exception as cleanup_error:
    
    return {
        "results": results,
        "count": len(results)
    }

@app.post("/extract-features-video")
async def extract_feature_video(files: List[UploadFile] = File(...), caption: Optional[str] = None):
    """
    Extract features from video files.
    Extracts frames and processes them with multi-modal pipeline.
    """
    all_results = []

    for file in files:
        video_name = f"{uuid.uuid4()}_{file.filename}"
        video_path = os.path.join(UPLOAD_DIR, video_name)

        try:
            # Save uploaded video
            content = await file.read()
            with open(video_path, "wb") as f:
                f.write(content)

            # Extract frames using FFmpeg
            frames = extract_frames_ffmpeg(video_path)

            # Process each frame
            frame_features = []
            frame_nsfw_probs = []
            
            for frame in frames:
                try:
                    features = get_combined_features(frame, caption)
                    frame_features.append(features)
                    frame_nsfw_probs.append(features["nsfw"]["predictions"])
                finally:
                    if os.path.exists(frame):
                        os.remove(frame)

            if not frame_features:
                raise ValueError("No frames extracted from video")

            # Aggregate visual embeddings (average)
            visual_embeddings = np.array([f["visual_embedding"] for f in frame_features])
            video_visual_embedding = np.mean(visual_embeddings, axis=0).tolist()
            
            # Aggregate ViT vision embeddings (average)
            vision_embeddings = np.array([f["vision_embedding"] for f in frame_features if f.get("vision_embedding")])
            video_vision_embedding = np.mean(vision_embeddings, axis=0).tolist() if vision_embeddings.size > 0 else []
            
            # Aggregate text embeddings (average, if available)
            text_embeddings = [f["text_embedding"] for f in frame_features if f["text_embedding"]]
            video_text_embedding = None
            if text_embeddings:
                text_emb_array = np.array(text_embeddings)
                video_text_embedding = np.mean(text_emb_array, axis=0).tolist() if text_emb_array.size > 0 else None
            
            # Aggregate OCR text (combine all)
            all_ocr_text = " ".join([f["ocr_text"] for f in frame_features if f["ocr_text"]])
            
            # Aggregate NSFW (average probabilities)
            avg_nsfw_probs = {}
            if frame_nsfw_probs:
                keys = frame_nsfw_probs[0].keys()
                for key in keys:
                    avg_nsfw_probs[key] = float(np.mean([p[key] for p in frame_nsfw_probs]))
            
            top_label = max(avg_nsfw_probs, key=avg_nsfw_probs.get) if avg_nsfw_probs else "unknown"
            
            video_nsfw_result = {
                "predictions": avg_nsfw_probs,
                "top_label": top_label,
                "probability": avg_nsfw_probs.get(top_label, 0.0)
            }

            # Determine content type
            content_type = "mixed" if all_ocr_text or caption else "aesthetic"

            # Save video embedding
            embedding_path = os.path.join(EMBEDDINGS_DIR, f"{video_name}_embedding.json")
            with open(embedding_path, "w") as f:
                json.dump({
                    "visual_embedding": video_visual_embedding,
                    "vision_embedding": video_vision_embedding,
                    "text_embedding": video_text_embedding
                }, f)

            all_results.append({
                "video": file.filename,
                "visual_embedding": video_visual_embedding,
                "vision_embedding": video_vision_embedding,
                "text_embedding": video_text_embedding,
                "ocr_text": all_ocr_text,
                "caption": caption or "",
                "content_type": content_type,
                **video_nsfw_result
            })
        except Exception as e:
            traceback.print_exc()
            all_results.append({
                "video": file.filename,
                "error": str(e)
            })
        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

    return {
        "results": all_results,
        "count": len(all_results)
    }

@app.post("/extract-features-text")
async def extract_text_feature(request: TextRequest):
    """
    Extract features from text using sentence transformers.
    Returns 768-dimensional embedding.
    """
    try:
        embedding = extract_text_embedding(request.text)
        return {
            "embedding": embedding,  # Already converted to list in extractor
            "length": len(embedding)
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare-text")
async def compare_text(request: TextCompareRequest):
    """
    Compare two text strings and return their similarity percentage.
    """
    try:
        emb1 = extract_text_embedding(request.text1)
        emb2 = extract_text_embedding(request.text2)

        if emb1 is None or emb2 is None or len(emb1) == 0 or len(emb2) == 0:
            return {"similarity": 0.0, "percentage": "0%"}

        # Convert to numpy arrays for calculation
        emb1_array = np.array(emb1)
        emb2_array = np.array(emb2)

        score = calculate_similarity(emb1_array, emb2_array)
        score = min(max(float(score), 0.0), 1.0)

        return {
            "similarity": score,
            "percentage": f"{round(score * 100, 2)}%"
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/classify-nsfw")
async def classify_image_nsfw(file: UploadFile = File(...)):
    """
    Classify an uploaded image for NSFW content (Safe, Suggestive, Sexual).
    """
    try:
        img_path = f"{UPLOAD_DIR}/{uuid.uuid4()}_{file.filename}"
        with open(img_path, "wb") as f:
            f.write(await file.read())
        
        result = classify_nsfw(img_path)
        
        if os.path.exists(img_path):
            os.remove(img_path)
            
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-ocr")
async def extract_ocr(file: UploadFile = File(...)):
    """
    Extract text from image using OCR.
    """
    try:
        img_path = f"{UPLOAD_DIR}/{uuid.uuid4()}_{file.filename}"
        with open(img_path, "wb") as f:
            f.write(await file.read())
        
        result = extract_text_from_image_detailed(img_path)
        
        if os.path.exists(img_path):
            os.remove(img_path)
        
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# Legacy endpoints for backward compatibility
@app.get("/similarity")
def similarity(a, b):
    vectorA = []
    vectorB = []
    with open(f"embeddings/{a}_embedding.json", "r") as f:
        vectorA = json.load(f)
    with open(f"embeddings/{b}_embedding.json", "r") as f:
        vectorB = json.load(f)
    return calculate_similarity(vectorA, vectorB)

@app.get("/get-embedding")
def get_embedding(filename):
    with open(f"embeddings/{filename}_embedding.json", "r") as f:
        return json.load(f)
