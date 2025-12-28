# uvicorn app.main:app --reload

from .video_frames_extractor import extract_frames_ffmpeg
from .similarity_calculator import calculate_similarity
from fastapi import FastAPI, HTTPException, File, UploadFile
from .extractor import extract_features, classify_nsfw
from .text_extractor import text_extractor
# Import model_manager to control model state
from .model_loader import model_manager
from typing import List, Optional
import os
import json
import uuid
import numpy as np
from pydantic import BaseModel

class TextRequest(BaseModel):
    text: str

class TextCompareRequest(BaseModel):
    text1: str
    text2: str

UPLOAD_DIR = "./uploads"
EMBEDDINGS_DIR = "./embeddings"
app = FastAPI()

import traceback
import sys

@app.post("/switch-model")
def switch_model(model_name: str):
    """
    Switch the active model for feature extraction.
    Options: 'vit'
    """
    try:
        model_manager.load_model(model_name)
        return {"status": "success", "current_model": model_name, "message": f"Switched to {model_name}"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/current-model")
def get_current_model():
    """
    Get the currently active model name.
    """
    return {"current_model": model_manager.current_model_name}
@app.post("/extract-features")
async def extract_feature(files: List[UploadFile] = File(...)):
    results = []
    from .extractor import get_combined_features
    
    for file in files:
        temp_id = str(uuid.uuid4())
        img_path = f"{UPLOAD_DIR}/{temp_id}_{file.filename}"
        
        # Save file
        content = await file.read()
        with open(img_path, "wb") as f:
            f.write(content)
        
        # Extract features and nsfw
        embedding_vec, nsfw_result = get_combined_features(img_path)
        
        # Save embedding to file
        with open(f"{EMBEDDINGS_DIR}/{file.filename}_embedding.json", "w") as f:
            f.write(json.dumps(embedding_vec))
        
        # Cleanup
        if os.path.exists(img_path):
            os.remove(img_path)
            
        results.append({
            "filename": file.filename,
            "embedding": embedding_vec,
            **nsfw_result
        })
        
    return {
        "results": results,
        "count": len(results)
    }

@app.post("/extract-features-video")
async def extract_feature_video(files: List[UploadFile] = File(...)):
    all_results = []
    from .extractor import get_combined_features

    for file in files:
        video_name = f"{uuid.uuid4()}_{file.filename}"
        video_path = os.path.join(UPLOAD_DIR, video_name)

        # Save uploaded video
        content = await file.read()
        with open(video_path, "wb") as f:
            f.write(content)

        # Extract frames using FFmpeg
        frames = extract_frames_ffmpeg(video_path)

        # Extract per frame
        frame_embeddings = []
        frame_nsfw_probs = [] # To aggregate probabilities
        
        for frame in frames:
            emb, nsfw = get_combined_features(frame)
            frame_embeddings.append(emb)
            frame_nsfw_probs.append(nsfw["predictions"])
            os.remove(frame)

        # Aggregate embeddings (average)
        video_embedding = np.mean(frame_embeddings, axis=0).tolist()
        
        # Aggregate NSFW (average probabilities)
        avg_nsfw_probs = {}
        if frame_nsfw_probs:
            keys = frame_nsfw_probs[0].keys()
            for key in keys:
                avg_nsfw_probs[key] = float(np.mean([p[key] for p in frame_nsfw_probs]))
        
        # Determine top label for video from averages
        top_label = max(avg_nsfw_probs, key=avg_nsfw_probs.get) if avg_nsfw_probs else "unknown"
        
        video_nsfw_result = {
            "predictions": avg_nsfw_probs,
            "top_label": top_label,
            "probability": avg_nsfw_probs.get(top_label, 0.0)
        }

        # Save video embedding
        embedding_path = os.path.join(EMBEDDINGS_DIR, f"{video_name}_embedding.json")
        with open(embedding_path, "w") as f:
            json.dump(video_embedding, f)

        # Add to response
        all_results.append({
            "video": file.filename, 
            "embedding": video_embedding,
            **video_nsfw_result
        })

        os.remove(video_path)

    return {
        "results": all_results,
        "count": len(all_results)
    }

@app.post("/extract-features-audio")
async def extract_audio(file: UploadFile = File(...)):
    # Save uploaded audio
    audio_name = f"{uuid.uuid4()}_{file.filename}"
    audio_path = os.path.join(UPLOAD_DIR, audio_name)
    content = await file.read()
    with open(audio_path, "wb") as f:
        f.write(content)

    # Load audio
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    y = np.reshape(y, [1, -1])

    # Extract embedding
    _, embeddings, _ = yamnet_model(y)
    audio_embedding = tf.reduce_mean(embeddings, axis=0).numpy()

    # Cleanup
    os.remove(audio_path)

    return {"embedding": audio_embedding.tolist(), "length": len(audio_embedding)}

@app.get("/similarity")
def similarity(a,b):
    vectorA=[]
    vectorB=[]
    with open(f"embeddings/{a}_embedding.json", "r") as f:
        vectorA=json.load(f)
    with open(f"embeddings/{b}_embedding.json", "r") as f:
        vectorB=json.load(f)
    return calculate_similarity(vectorA,vectorB)

@app.get("/get-embedding")
def get_embedding(filename):
    with open(f"embeddings/{filename}_embedding.json", "r") as f:
        return json.load(f)

@app.post("/extract-features-text")
async def extract_text_feature(request: TextRequest):
    """
    Extract features from text.
    """
    try:
        embedding = text_extractor.extract_features(request.text)
        return {
            "embedding": embedding,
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
        # Generate embeddings for both texts
        emb1 = text_extractor.extract_features(request.text1)
        emb2 = text_extractor.extract_features(request.text2)

        if not emb1 or not emb2:
            return {"similarity": 0.0, "percentage": "0%"}

        # Calculate cosine similarity
        score = calculate_similarity(np.array(emb1), np.array(emb2))
        
        # Guard against slight float overflows (e.g., 1.0000001)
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
        
        # Cleanup
        if os.path.exists(img_path):
            os.remove(img_path)
            
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
