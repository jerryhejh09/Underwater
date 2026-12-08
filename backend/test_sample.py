from pathlib import Path
import numpy as np
from PIL import Image
from main import process_and_cache, SAMPLES_DIR, OUTPUTS_DIR


def save_debug_strip(job_id: str) -> None:
    job_dir = OUTPUTS_DIR / job_id
    raw_rgb = np.array(Image.open(job_dir / "source.png"))
    mask_rgba = np.array(Image.open(job_dir / "mask_pack.png"))
    aux_rgba = np.array(Image.open(job_dir / "aux_pack.png"))

    skin = mask_rgba[:, :, 0:1] / 255.0
    suit = mask_rgba[:, :, 1:2] / 255.0
    reef = mask_rgba[:, :, 2:3] / 255.0
    marine = aux_rgba[:, :, 0:1] / 255.0

    dim = raw_rgb.astype(np.float32) * 0.30
    overlay = (
        dim
        + skin * np.array([255, 100, 45], dtype=np.float32) * 0.85
        + suit * np.array([195, 75, 255], dtype=np.float32) * 0.85
        + marine * np.array([15, 225, 250], dtype=np.float32) * 0.85
        + reef * np.array([50, 225, 120], dtype=np.float32) * 0.80
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    skin_vis = np.repeat(mask_rgba[:, :, 0:1], 3, axis=-1)
    suit_vis = np.repeat(mask_rgba[:, :, 1:2], 3, axis=-1)
    marine_vis = np.repeat(aux_rgba[:, :, 0:1], 3, axis=-1)
    reef_vis = np.repeat(mask_rgba[:, :, 2:3], 3, axis=-1)

    strip = np.concatenate([raw_rgb, overlay, skin_vis, suit_vis, marine_vis, reef_vis], axis=1)
    # Resize strip if huge so it's easy to view
    h, w = strip.shape[:2]
    if w > 2400:
        scale = 2400.0 / w
        strip_pil = Image.fromarray(strip).resize((2400, int(round(h * scale))), Image.Resampling.LANCZOS)
    else:
        strip_pil = Image.fromarray(strip)

    out_path = job_dir / "debug_v2_masks.jpg"
    strip_pil.save(out_path, quality=90)
    print(f"Saved {out_path}")


def main() -> None:
    targets = [
        ("builtin_freedive_sample", SAMPLES_DIR / "sample_raw.png"),
    ]
    for uid in ["upload_3177f6e1d45c", "upload_3cbdd39474f5"]:
        for cand in (OUTPUTS_DIR / uid).glob("original.*"):
            targets.append((uid, cand))
            break

    for job_id, img_path in targets:
        payload = process_and_cache(img_path, job_id)
        print(f"[{job_id}] -> {payload['diagnostics']}")
        save_debug_strip(job_id)


if __name__ == "__main__":
    main()
