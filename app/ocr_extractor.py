"""
OCR module for extracting text from images
"""
from .model_loader import model_manager
from PIL import Image
from typing import List, Optional
import re

def extract_text_from_image(image_path: str) -> str:
    """
    Extract text from an image using OCR.
    Returns combined text from all detected text regions.
    """
    try:
        reader = model_manager.get_ocr()
        results = reader.readtext(image_path)
        
        # Combine all detected text
        text_parts = []
        for (bbox, text, confidence) in results:
            if confidence > 0.5:  # Filter low-confidence detections
                text_parts.append(text.strip())
        
        combined_text = " ".join(text_parts)
        # Clean up: remove extra whitespace
        combined_text = re.sub(r'\s+', ' ', combined_text).strip()
        
        return combined_text
    except Exception as e:
        return ""

def extract_text_from_image_detailed(image_path: str) -> dict:
    """
    Extract text from image with detailed information.
    Returns dict with text, confidence scores, and bounding boxes.
    """
    try:
        reader = model_manager.get_ocr()
        results = reader.readtext(image_path)
        
        text_parts = []
        details = []
        
        for (bbox, text, confidence) in results:
            if confidence > 0.5:
                text_parts.append(text.strip())
                details.append({
                    "text": text.strip(),
                    "confidence": float(confidence),
                    "bbox": bbox
                })
        
        combined_text = " ".join(text_parts)
        combined_text = re.sub(r'\s+', ' ', combined_text).strip()
        
        return {
            "text": combined_text,
            "word_count": len(combined_text.split()),
            "detections": details,
            "detection_count": len(details)
        }
    except Exception as e:
        return {
            "text": "",
            "word_count": 0,
            "detections": [],
            "detection_count": 0
        }





