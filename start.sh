#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "⚡ 构建前端 WebGL2 调色工作台..."
npm run build --prefix "$ROOT_DIR/frontend"

echo "🌊 启动 AquaStrobe AI 服务: http://127.0.0.1:8000"
cd "$ROOT_DIR/backend"
exec "$ROOT_DIR/backend/.venv/bin/uvicorn" main:app --host 127.0.0.1 --port 8000
