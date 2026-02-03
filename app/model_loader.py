"""
Model Manager for loading and managing multiple ML models:
- CLIP for visual embeddings with semantic understanding
- Sentence Transformers for text embeddings
- OCR model for text extraction from images
- Optional: BLIP-2 for auto-captioning
"""
import torch
from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer, AutoProcessor, MusicgenForConditionalGeneration
from sentence_transformers import SentenceTransformer
import easyocr
from typing import Optional, Tuple, Dict, Any

class ModelManager:
    def __init__(self):
        self.clip_model: Optional[CLIPModel] = None
        self.clip_image_processor: Optional[CLIPImageProcessor] = None
        self.clip_tokenizer: Optional[CLIPTokenizer] = None
        self.text_model: Optional[SentenceTransformer] = None
        self.ocr_reader: Optional[Any] = None
        self.music_processor: Optional[AutoProcessor] = None
        self.music_model: Optional[MusicgenForConditionalGeneration] = None
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Lazy loading - models loaded on first use
        self._clip_loaded = False
        self._text_loaded = False
        self._ocr_loaded = False
        self._music_loaded = False

    def load_clip(self):
        """Load CLIP model for visual embeddings"""
        if self._clip_loaded and self.clip_model is not None:
            return self.clip_model, self.clip_image_processor, self.clip_tokenizer
        
        model_name = "openai/clip-vit-base-patch32"  # Good balance of speed/quality
        self.clip_model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(model_name)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.clip_model.eval()
        self._clip_loaded = True
        return self.clip_model, self.clip_image_processor, self.clip_tokenizer

    def load_text_model(self):
        """Load sentence transformer for text embeddings"""
        if self._text_loaded and self.text_model is not None:
            return self.text_model
        
        # Using a larger model for better quality (384 -> 768 dimensions)
        model_name = "sentence-transformers/all-mpnet-base-v2"  # 768-dim, better quality
        self.text_model = SentenceTransformer(model_name, device=self.device)
        self._text_loaded = True
        return self.text_model

    def load_ocr(self):
        """Load OCR model for text extraction"""
        if self._ocr_loaded and self.ocr_reader is not None:
            return self.ocr_reader
        
        # EasyOCR supports 80+ languages, auto-detects
        # Using GPU if available, otherwise CPU
        self.ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        self._ocr_loaded = True
        return self.ocr_reader

    def load_music_gen(self):
        """Load MusicGen model for tone generation"""
        if self._music_loaded and self.music_model is not None:
            return self.music_processor, self.music_model

        model_name = "facebook/musicgen-small"
        self.music_processor = AutoProcessor.from_pretrained(model_name)
        self.music_model = MusicgenForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.music_model.eval()
        self._music_loaded = True
        return self.music_processor, self.music_model

    def get_clip(self) -> Tuple[CLIPModel, CLIPImageProcessor, CLIPTokenizer]:
        """Get CLIP model, image processor, and tokenizer (lazy load)"""
        return self.load_clip()

    def get_text_model(self) -> SentenceTransformer:
        """Get text embedding model (lazy load)"""
        return self.load_text_model()

    def get_ocr(self) -> Any:
        """Get OCR reader (lazy load)"""
        return self.load_ocr()
    
    def get_music_model(self) -> Tuple[AutoProcessor, MusicgenForConditionalGeneration]:
        """Get MusicGen model (lazy load)"""
        return self.load_music_gen()

    def unload_all(self):
        """Unload all models to free memory"""
        if self.clip_model is not None:
            del self.clip_model
            self.clip_model = None
        if self.text_model is not None:
            del self.text_model
            self.text_model = None
        if self.ocr_reader is not None:
            del self.ocr_reader
            self.ocr_reader = None
        if self.music_model is not None:
            del self.music_model
            self.music_model = None
            
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        self._clip_loaded = False
        self._text_loaded = False
        self._ocr_loaded = False
        self._music_loaded = False

# Global singleton
model_manager = ModelManager()
