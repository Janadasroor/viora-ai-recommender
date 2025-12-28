from sentence_transformers import SentenceTransformer
import numpy as np

class TextExtractor:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
    
    def extract_features(self, text: str):
        """
        Extract features from a single text string.
        """
        if not text:
            return []
        
        embedding = self.model.encode(text)
        return embedding.tolist()

# Singleton instance
text_extractor = TextExtractor()
