import numpy as np
import torch
import torch.nn.functional as F
from .model_loader import model_manager
from PIL import Image

def get_combined_features(img_path: str):
    """
    Get both embedding vector and NSFW classification in one pass.
    """
    model, processor, model_name = model_manager.get_model()
    
    if model_name != "vit":
        raise RuntimeError(f"Unexpected model type active: {model_name}")

    # Load image
    img = Image.open(img_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Preprocess
    inputs = processor(images=img, return_tensors="pt")
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
        # model is ViTForImageClassification
        # logits for classification
        logits = outputs.logits
        probabilities = F.softmax(logits, dim=-1)[0]
        
        # Base vit features for embedding (last hidden state CLS token)
        # In ViTForImageClassification, the base model is usually at model.vit
        # We can also get it from outputs.hidden_states if output_hidden_states=True
        # but using model.vit is more direct if we want the standard implementation.
        
        # Instead of doing a separate call, we can use the model's internal base model
        base_outputs = model.vit(**inputs)
        features = base_outputs.last_hidden_state[:, 0, :]

    # Classification results
    id2label = model.config.id2label
    nsfw_predictions = {
        id2label[i]: float(prob) 
        for i, prob in enumerate(probabilities)
    }
    top_label = id2label[int(torch.argmax(probabilities))]
    
    nsfw_result = {
        "predictions": nsfw_predictions,
        "top_label": top_label,
        "probability": float(torch.max(probabilities))
    }
    
    embedding = features.detach().cpu().numpy().flatten().tolist()
    
    return embedding, nsfw_result

def extract_features(img_path: str):
    """
    Extract embedding vector (CLS token) from image.
    """
    embedding, _ = get_combined_features(img_path)
    return embedding

def classify_nsfw(img_path: str):
    """
    Classify image into Safe, Sexual, or Suggestive.
    """
    _, nsfw_result = get_combined_features(img_path)
    return nsfw_result
