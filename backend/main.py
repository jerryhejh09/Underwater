import hashlib
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from pipeline import UnderwaterMaskEngine, decode_image_file

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = WORKSPACE_ROOT / "samples"
OUTPUTS_DIR = WORKSPACE_ROOT / "backend" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

PIPELINE_CACHE_VERSION = 10

app = FastAPI(title="AquaStrobe AI Backend", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/static/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

engine = UnderwaterMaskEngine()


def process_and_cache(image_path: Path, job_id: str) -> dict:
    job_dir = OUTPUTS_DIR / job_id
    mask_path = job_dir / "mask_pack.png"
    aux_path = job_dir / "aux_pack.png"
    raw_out_path = job_dir / "source.png"
    meta_path = job_dir / "meta.json"

    if mask_path.exists() and aux_path.exists() and raw_out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("diagnostics", {}).get("pipeline_version") == PIPELINE_CACHE_VERSION:
            return meta

    job_dir.mkdir(parents=True, exist_ok=True)
    rgb = decode_image_file(image_path, max_edge=2560)
    result = engine.analyze(rgb)

    Image.fromarray(rgb).save(raw_out_path, format="PNG")
    Image.fromarray(result["mask_pack"], mode="RGBA").save(mask_path, format="PNG")
    Image.fromarray(result["aux_pack"], mode="RGBA").save(aux_path, format="PNG")

    payload = {
        "jobId": job_id,
        "rawUrl": f"/static/outputs/{job_id}/source.png",
        "maskUrl": f"/static/outputs/{job_id}/mask_pack.png",
        "auxUrl": f"/static/outputs/{job_id}/aux_pack.png",
        "referenceUrl": None,
        "diagnostics": result["diagnostics"],
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": PIPELINE_CACHE_VERSION, "device": str(engine.device)}


@app.get("/api/sample")
def get_builtin_sample() -> dict:
    sample_raw = SAMPLES_DIR / "sample_raw.png"
    sample_ref = SAMPLES_DIR / "sample_reference.png"
    if not sample_raw.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")

    payload = process_and_cache(sample_raw, "builtin_freedive_sample")
    if sample_ref.exists():
        payload["referenceUrl"] = "/static/samples/sample_reference.png"
    payload["title"] = "自由潜悬崖样片 (Martin Zapanta 风格对比)"
    return payload


@app.post("/api/analyze")
async def analyze_upload(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    digest = hashlib.sha1(content).hexdigest()[:12]
    suffix = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
    job_id = f"upload_{digest}"
    job_dir = OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    orig_path = job_dir / f"original{suffix}"
    orig_path.write_bytes(content)

    payload = process_and_cache(orig_path, job_id)
    payload["title"] = file.filename or "自定义上传照片"
    return payload


FRONTEND_DIST = WORKSPACE_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
