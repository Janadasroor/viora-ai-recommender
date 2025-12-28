from transformers import ViTForImageClassification, ViTImageProcessor

class ModelManager:
    def __init__(self):
        self.current_model_name = None
        self.model = None
        self.processor = None
        # Default to ViT
        self.load_model("vit")

    def load_model(self, model_name):
        if model_name == self.current_model_name and self.model is not None:
            return

        if model_name == "vit":
            repo_id = "JanadaSroor/vit-nsfw-classifier"
            self.processor = ViTImageProcessor.from_pretrained(repo_id)
            # Load classification model which also contains the base ViT for embeddings
            self.model = ViTForImageClassification.from_pretrained(repo_id)
            self.current_model_name = "vit"
            print(f"ViT ({repo_id}) loaded for classification and embeddings.")
        else:
            raise ValueError(f"Unknown model name: {model_name}. Only 'vit' is supported.")

    def get_model(self):
        return self.model, self.processor, self.current_model_name

# Global singleton
model_manager = ModelManager()
