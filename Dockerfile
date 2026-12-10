# =============================================================================
# Stage 1: Build React + TypeScript + WebGL2 Frontend
# =============================================================================
FROM node:20-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm config set registry https://registry.npmmirror.com \
    && (npm ci --no-audit --no-fund || npm install --no-audit --no-fund)
COPY frontend/ ./
RUN npm run build

# =============================================================================
# Stage 2: Python 3.11 FastAPI + 5-Layer Underwater AI Backend (ModelScope / HF Ready)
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

# Create non-root user (UID 1000)
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch first (saves ~2.5 GB of unused CUDA layers)
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining backend dependencies via China-friendly mirror
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r /app/requirements.txt

# Copy backend code, root entrypoint, built-in sample, and compiled frontend bundle
COPY app.py /app/app.py
COPY backend/main.py backend/pipeline.py /app/backend/
COPY samples/ /app/samples/
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

# Prepare writable cache & output directories for UID 1000
RUN mkdir -p /app/backend/.models_cache /app/backend/outputs \
    && chown -R user:user /app

USER user

# Use China-accessible Hugging Face mirror by default (override via env if needed)
ENV HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/app/backend/.models_cache/hf \
    TORCH_HOME=/app/backend/.models_cache/torch \
    YOLO_CONFIG_DIR=/app/backend/.models_cache/ultralytics \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Pre-download & verify all 5 lightweight AI models (~280 MB total) at build time
RUN cd /app/backend/.models_cache \
    && python -c "from pathlib import Path; from ultralytics import YOLOE; p = Path('yoloe-11s-seg-pf.pt'); YOLOE(str(p) if p.exists() else 'yoloe-11s-seg-pf.pt')" \
    && cd /app \
    && python -c "import sys; sys.path.insert(0, '/app/backend'); from pipeline import UnderwaterMaskEngine; UnderwaterMaskEngine().ensure_loaded()"

EXPOSE 7860

CMD ["python", "/app/app.py"]
