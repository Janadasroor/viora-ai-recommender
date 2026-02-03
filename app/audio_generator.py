import torch
import numpy as np
import scipy.io.wavfile
import uuid
import os
from .model_loader import model_manager

# Ensure directories exist
OUTPUT_DIR = "./generated_audio"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_tone(prompt: str, duration: int = 2) -> dict:
    """
    Generate a tone/sound effect from text prompt using MusicGen.
    Arguments:
        prompt: Text description of the sound (e.g. "facebook like sound")
        duration: Duration in seconds (default 2s for tones)
    Returns:
        Dictionary with filepath and metadata
    """
    try:
        processor, model = model_manager.get_music_model()
        
        inputs = processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        # Estimate tokens (approx 50 tokens per second for MusicGen)
        # 1 sec approx 50 tokens. 
        max_tokens = int(duration * 50)
        # Cap duration to prevent abuse (max 10 seconds for tones)
        if max_tokens > 500: max_tokens = 500 
        if max_tokens < 10: max_tokens = 10

        # Generate
        with torch.no_grad():
            audio_values = model.generate(**inputs, max_new_tokens=max_tokens)
        
        # Post-process
        sampling_rate = model.config.audio_encoder.sampling_rate
        audio_data = audio_values[0, 0].cpu().numpy()
        
        # Convert float32 [-1, 1] to int16 for WAV compatibility
        audio_data_int16 = (audio_data * 32767).astype(np.int16)
        
        # Save to file
        filename = f"tone_{uuid.uuid4()}.wav"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        scipy.io.wavfile.write(filepath, rate=sampling_rate, data=audio_data_int16)
        
        return {
            "success": True,
            "filepath": filepath,
            "filename": filename,
            "duration": duration,
            "prompt": prompt,
            "sampling_rate": sampling_rate
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
