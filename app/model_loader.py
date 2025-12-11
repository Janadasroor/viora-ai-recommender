import tensorflow as tf
from tensorflow.keras.applications import ResNet50

# Load once at startup
def load_model():
    model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    print("ResNet50 loaded.")
    return model

# Global singleton
model = load_model()
