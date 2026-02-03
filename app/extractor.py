"""
Multi-modal feature extraction:
- CLIP for visual embeddings
- OCR for text extraction from images
- Text embeddings for captions and OCR text
- NSFW classification (keeping existing ViT-based classifier for backward compatibility)
"""
import os
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Dict, Optional, List
import numpy as np
from .model_loader import model_manager
from .ocr_extractor import extract_text_from_image, extract_text_from_image_detailed
from transformers import ViTForImageClassification, ViTImageProcessor

# Keep ViT for NSFW classification (backward compatibility)
_vit_nsfw_model = None
_vit_nsfw_processor = None

def _load_nsfw_classifier():
    """Lazy load NSFW classifier"""
    global _vit_nsfw_model, _vit_nsfw_processor
    if _vit_nsfw_model is None:
        repo_id = "JanadaSroor/vit-nsfw-classifier"
        _vit_nsfw_processor = ViTImageProcessor.from_pretrained(repo_id)
        _vit_nsfw_model = ViTForImageClassification.from_pretrained(repo_id)
        _vit_nsfw_model.eval()
    return _vit_nsfw_model, _vit_nsfw_processor

def extract_clip_embedding(img_path: str) -> np.ndarray:
    """
    Extract visual embedding using CLIP.
    Returns 512-dimensional vector.
    """
    clip_model, clip_image_processor, clip_tokenizer = model_manager.get_clip()
    
    # Load and preprocess image
    img = Image.open(img_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Process image
    inputs = clip_image_processor(images=img, return_tensors="pt")
    inputs = {k: v.to(model_manager.device) for k, v in inputs.items()}
    
    # Get image embedding
    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)
        # Normalize
        image_features = F.normalize(image_features, p=2, dim=1)
    
    embedding = image_features.cpu().numpy().flatten()
    return embedding.tolist()  # Convert to Python list

def extract_text_embedding(text: str) -> np.ndarray:
    """
    Extract text embedding using sentence transformers.
    Returns 768-dimensional vector.
    """
    if not text or not text.strip():
        # Return zero vector if no text
        text_model = model_manager.get_text_model()
        return np.zeros(text_model.get_sentence_embedding_dimension())
    
    text_model = model_manager.get_text_model()
    embedding = text_model.encode(text, normalize_embeddings=True)
    return embedding.tolist()  # Convert to Python list

def classify_nsfw(img_path: str) -> Dict:
    """
    Classify image for NSFW content using ViT classifier.
    Returns both predictions and visual features for ranking.
    """
    model, processor = _load_nsfw_classifier()
    
    img = Image.open(img_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False)
        logits = outputs.logits
        probabilities = F.softmax(logits, dim=-1)[0]
        
        # Extract visual features (pooler_output is typically used for classification)
        # ViTForImageClassification has pooler_output if the model was trained with it
        # Otherwise we can use the mean of the last hidden state or the [CLS] token
        visual_features = None
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            visual_features = outputs.pooler_output
        else:
            # Fallback to [CLS] token embedding (first token)
            # We need hidden states for this, but let's try to get them efficiently
            outputs_with_hidden = model(**inputs, output_hidden_states=True)
            visual_features = outputs_with_hidden.hidden_states[-1][:, 0, :]
            
        # Normalize for cosine similarity ranking
        visual_features = F.normalize(visual_features, p=2, dim=1)
        vision_embedding = visual_features.cpu().numpy().flatten().tolist()
    
    id2label = model.config.id2label
    nsfw_predictions = {
        id2label[i]: float(prob) 
        for i, prob in enumerate(probabilities)
    }
    top_label = id2label[int(torch.argmax(probabilities))]
    
    return {
        "predictions": nsfw_predictions,
        "top_label": top_label,
        "probability": float(torch.max(probabilities)),
        "vision_embedding": vision_embedding # Added for ranking
    }

def extract_vit_vision_embedding(img_path: str) -> List[float]:
    """
    Helper to extract only the vision embedding from the ViT model.
    """
    result = classify_nsfw(img_path)
    return result.get("vision_embedding", [])

def get_combined_features(img_path: str, caption: Optional[str] = None) -> Dict:
    """
    Extract all features from an image:
    - CLIP visual embedding (512-dim) - for semantic meaning
    - ViT visual embedding (768-dim) - for pure visual/aesthetic similarity
    - OCR text extraction
    - Combined text embedding (caption + OCR, 768-dim)
    - NSFW classification
    - Image-text alignment score
    
    Args:
        img_path: Path to image file
        caption: Optional caption text from user
    
    Returns:
        Dictionary with all extracted features
    """
    # 1. Extract CLIP visual embedding
    visual_embedding = extract_clip_embedding(img_path)
    
    # 2. Extract text from image using OCR
    ocr_result = extract_text_from_image_detailed(img_path)
    ocr_text = ocr_result["text"]
    
    # 3. Combine caption and OCR text
    combined_text = ""
    if caption:
        combined_text = caption
    if ocr_text:
        if combined_text:
            combined_text = f"{combined_text} {ocr_text}"
        else:
            combined_text = ocr_text
    
    # 4. Generate text embedding
    text_embedding = extract_text_embedding(combined_text) if combined_text else None
    
    # 5. Calculate image-text alignment using CLIP
    alignment_score = 0.0
    if combined_text and text_embedding is not None:
        clip_model, clip_image_processor, clip_tokenizer = model_manager.get_clip()
        
        img = Image.open(img_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Process image and text separately
        image_inputs = clip_image_processor(images=img, return_tensors="pt")
        text_inputs = clip_tokenizer(
            [combined_text],
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        # Move to device
        image_inputs = {k: v.to(model_manager.device) for k, v in image_inputs.items()}
        text_inputs = {k: v.to(model_manager.device) for k, v in text_inputs.items()}
        
        with torch.no_grad():
            # Get image and text features separately
            image_features = clip_model.get_image_features(**image_inputs)
            text_features = clip_model.get_text_features(**text_inputs)
            
            # Normalize and compute similarity
            image_features = F.normalize(image_features, p=2, dim=1)
            text_features = F.normalize(text_features, p=2, dim=1)
            
            # Cosine similarity
            alignment_score = float(torch.cosine_similarity(image_features, text_features).item())
    
    # 6. NSFW classification & ViT Vision Embedding
    nsfw_result = classify_nsfw(img_path)
    vit_vision_embedding = nsfw_result.pop("vision_embedding", None)
    
    # 7. Determine content type
    content_type = _classify_content_type(ocr_text, caption, alignment_score)
    
    return {
        "visual_embedding": visual_embedding.tolist() if hasattr(visual_embedding, 'tolist') else visual_embedding,
        "vision_embedding": vit_vision_embedding,
        "text_embedding": text_embedding.tolist() if text_embedding is not None and hasattr(text_embedding, 'tolist') else text_embedding,
        "ocr_text": ocr_text,
        "ocr_details": ocr_result,
        "caption": caption or "",
        "combined_text": combined_text,
        "alignment_score": alignment_score,
        "content_type": content_type,
        "nsfw": nsfw_result
    }

def _classify_content_type(ocr_text: str, caption: str, alignment_score: float) -> str:
    """
    Classify content type based on extracted features.
    Returns: 'meme', 'aesthetic', 'mixed', or 'text_only'
    """
    has_ocr = bool(ocr_text and len(ocr_text.strip()) > 0)
    has_caption = bool(caption and len(caption.strip()) > 0)
    
    if has_ocr and has_caption:
        return "mixed"
    elif has_ocr:
        # Text overlay suggests meme
        return "meme"
    elif has_caption:
        if alignment_score > 0.3:
            # High alignment = mixed content
            return "mixed"
        else:
            # Low alignment = aesthetic with caption
            return "aesthetic"
    else:
        # No text at all = aesthetic
        return "aesthetic"

def extract_features(img_path: str):
    """
    Legacy function for backward compatibility.
    Returns only visual embedding (for migration period).
    """
    visual_embedding = extract_clip_embedding(img_path)
    return visual_embedding.tolist()
