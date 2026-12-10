# =============================================================================
# Stage 1: Build React + TypeScript + WebGL2 Frontend
# =============================================================================
FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# =============================================================================
# Stage 2: Python 3.11 FastAPI + 5-Layer Underwater AI Backend (HF Spaces Ready)
# =============================================================================
FROM python:3.11-slim

# System libraries for OpenCV, rawpy, and PyTorch OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000) required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first (saves ~2.5 GB of unused CUDA layers on CPU Spaces)
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining backend dependencies
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend code, built-in sample, and compiled frontend bundle
COPY backend/main.py backend/pipeline.py /app/backend/
COPY samples/ /app/samples/
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

# Prepare writable cache & output directories for UID 1000
RUN mkdir -p /app/backend/.models_cache /app/backend/outputs \
    && chown -R user:user /app

USER user

# Use official Hugging Face Hub inside HF Spaces (fast native download)
ENV HF_ENDPOINT=https://huggingface.co \
    HF_HOME=/app/backend/.models_cache/hf \
    TORCH_HOME=/app/backend/.models_cache/torch \
    YOLO_CONFIG_DIR=/app/backend/.models_cache/ultralytics \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Pre-download & verify all 5 lightweight AI models (~280 MB total) at build time for instant startup
RUN cd /app/backend/.models_cache \
    && python -c "from ultralytics import YOLOE; YOLOE('yoloe-11s-seg-pf.pt')" \
    && cd /app \
    && python -c "import sys; sys.path.insert(0, '/app/backend'); from pipeline import UnderwaterMaskEngine; UnderwaterMaskEngine().ensure_loaded()"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-7860}"]
