
import sys
import os

# Add parent dir to path to find app
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from app.model_loader import model_manager
    model, processor, name = model_manager.get_model()
    print(f"Loaded model: {name}")
    
    if name == 'vit':
        print("SUCCESS: Default model is ViT")
        sys.exit(0)
    else:
        print(f"FAILURE: Default model is {name}, expected 'vit'")
        sys.exit(1)
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
