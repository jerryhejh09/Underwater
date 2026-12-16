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

try:
    import gradio as gr
except ImportError:
    gr = None

if gr is not None:
    os.environ["AQUASTROBE_USE_GRADIO"] = "1"

import uvicorn
from main import app as fastapi_app, FRONTEND_DIST, SAMPLES_DIR, PIPELINE_CACHE_VERSION  # noqa: E402


FULLSCREEN_CSS = """
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    background: #07111e !important;
}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain {
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}
footer { display: none !important; }
#aquastrobe-frame-wrap {
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
}
"""


def _iframe_html(studio_url: str = f"/studio/?v={PIPELINE_CACHE_VERSION}") -> str:
    return (
        f'<iframe src="{studio_url}" '
        'style="width:100%;height:100vh;min-height:820px;border:none;display:block;background:#07111e;" '
        'allow="clipboard-read; clipboard-write; fullscreen"></iframe>'
    )


def _resolve_studio_url(request: "gr.Request") -> str:
    try:
        headers = getattr(request, "headers", {}) or {}
        host = headers.get("x-forwarded-host") or headers.get("host")
        if host:
            proto = headers.get("x-forwarded-proto")
            if not proto:
                proto = "http" if ("127.0.0.1" in host or "localhost" in host) else "https"
            return _iframe_html(f"{proto}://{host}/studio/?v={PIPELINE_CACHE_VERSION}")
    except Exception:
        pass
    return _iframe_html(f"/studio/?v={PIPELINE_CACHE_VERSION}")


def build_app():
    if gr is None:
        return fastapi_app

    try:
        demo = gr.Blocks(title="AquaStrobe AI", css=FULLSCREEN_CSS)
    except TypeError:
        demo = gr.Blocks(title="AquaStrobe AI")

    with demo:
        frame = gr.HTML(_iframe_html(f"/studio/?v={PIPELINE_CACHE_VERSION}"), elem_id="aquastrobe-frame-wrap")
        demo.load(fn=_resolve_studio_url, inputs=None, outputs=frame)

    return gr.mount_gradio_app(fastapi_app, demo, path="/")


app = build_app()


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
        f"gradio={'enabled' if gr is not None else 'disabled'} | "
        f"FRONTEND_DIST={FRONTEND_DIST} (exists={FRONTEND_DIST.exists()}) | "
        f"SAMPLES_DIR={SAMPLES_DIR} | HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}",
        flush=True,
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
