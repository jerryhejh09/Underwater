import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import uvicorn
from main import app, FRONTEND_DIST, SAMPLES_DIR  # noqa: E402


def resolve_port() -> int:
    for key in ("GRADIO_SERVER_PORT", "PORT", "SERVER_PORT"):
        val = os.environ.get(key)
        if val and val.isdigit():
            return int(val)
    return 7860


if __name__ == "__main__":
    port = resolve_port()
    print(
        f"[AquaStrobe AI] Starting on 0.0.0.0:{port} | "
        f"FRONTEND_DIST={FRONTEND_DIST} (exists={FRONTEND_DIST.exists()}) | "
        f"SAMPLES_DIR={SAMPLES_DIR} | HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}",
        flush=True,
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
