# How to Start the Embedding Service

## Option 1: Local Development (Recommended for Development)

### Prerequisites
- Python 3.11+ installed
- Virtual environment activated (or create one)

### Steps

1. **Navigate to the project directory:**
   ```bash
   cd /home/jnd/python_projects/embedding_sys
   ```

2. **Activate virtual environment (if not already active):**
   ```bash
   source venv/bin/activate
   ```

3. **Install dependencies (if not already installed):**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the server:**
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

   Or using the Python module syntax:
   ```bash
   python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```

### Verify it's running:
- Health check: `curl http://localhost:8000/health`
- API docs: Open `http://localhost:8000/docs` in your browser

---

## Option 2: Docker (Recommended for Production)

### Steps

1. **Navigate to the project directory:**
   ```bash
   cd /home/jnd/python_projects/embedding_sys
   ```

2. **Build and start the service:**
   ```bash
   docker-compose up -d
   ```

3. **View logs:**
   ```bash
   docker-compose logs -f
   ```

4. **Stop the service:**
   ```bash
   docker-compose down
   ```

### Verify it's running:
- Health check: `curl http://localhost:8000/health`
- API docs: Open `http://localhost:8000/docs` in your browser

---

## Environment Variables (Optional)

You can set these environment variables before starting:

```bash
export QDRANT_URL=http://localhost:6333
export MEDIA_STORAGE_PATH=/path/to/media
export USE_GPU=true  # If you have GPU support
```

Or create a `.env` file in the project root:
```
QDRANT_URL=http://localhost:6333
MEDIA_STORAGE_PATH=/path/to/media
USE_GPU=false
```

---

## Quick Start Script

You can also create a simple startup script:

```bash
#!/bin/bash
cd /home/jnd/python_projects/embedding_sys
source venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Save as `start.sh`, make it executable: `chmod +x start.sh`, then run: `./start.sh`

---

## Troubleshooting

### Port already in use:
```bash
# Find process using port 8000
lsof -i :8000
# Kill it or use a different port
uvicorn app.main:app --reload --port 8001
```

### Models not loading:
- First request will download models (can take a few minutes)
- Check internet connection
- Ensure sufficient disk space (~2-3GB for models)

### GPU not working:
- Verify CUDA is installed: `nvidia-smi`
- Install GPU-enabled PyTorch if needed
- Set `USE_GPU=true` in environment





