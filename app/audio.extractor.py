import tensorflow as tf
import tensorflow_hub as hub
import librosa
import numpy as np

# Load YAMNet model from TF Hub
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

# Load and preprocess audio
audio_path = "audio.wav"
y, sr = librosa.load(audio_path, sr=16000, mono=True)  # YAMNet expects 16kHz
y = np.reshape(y, [1, -1])  # shape: (1, samples)

# Run through model
scores, embeddings, spectrogram = yamnet_model(y)

# Aggregate embeddings
audio_embedding = tf.reduce_mean(embeddings, axis=0).numpy()  # shape: (1024,)
print("Audio embedding shape:", audio_embedding.shape)
