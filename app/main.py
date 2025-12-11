from fastapi import FastAPI
from .extractor import extract_features
from fastapi import File, UploadFile
UPLOAD_DIR = "./uploads"
app = FastAPI()
@app.post("/extract-features")
def extract_feature(file: UploadFile = File(...)):
    img_path = f"{UPLOAD_DIR}/{file.filename}"
    with open(img_path, "wb") as f:
        f.write(file.file.read())
    return {
        "embedding": extract_features(img_path),
        "embedding_length": len(extract_features(img_path))
    }