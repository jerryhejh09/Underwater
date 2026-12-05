from pathlib import Path
import numpy as np
from PIL import Image
from main import process_and_cache, SAMPLES_DIR, OUTPUTS_DIR


def main() -> None:
    sample_raw = SAMPLES_DIR / "sample_raw.png"
    payload = process_and_cache(sample_raw, "builtin_freedive_sample")
    print("Analysis payload:", payload)

    mask_path = OUTPUTS_DIR / "builtin_freedive_sample" / "mask_pack.png"
    mask_rgba = np.array(Image.open(mask_path))
    raw_rgb = np.array(Image.open(sample_raw))

    # Build a diagnostic visual strip: [Raw | Skin (Red) | Wetsuit (Yellow) | Reef (Green) | Depth (Magma-like)]
    h, w = raw_rgb.shape[:2]
    skin = mask_rgba[:, :, 0:1] / 255.0
    suit = mask_rgba[:, :, 1:2] / 255.0
    reef = mask_rgba[:, :, 2:3] / 255.0
    depth = mask_rgba[:, :, 3:4] / 255.0

    # Colorize composite overlay on dimmed raw
    dim = raw_rgb.astype(np.float32) * 0.35
    overlay = (
        dim
        + skin * np.array([255, 95, 50], dtype=np.float32) * 0.75
        + suit * np.array([230, 60, 255], dtype=np.float32) * 0.75
        + reef * np.array([60, 230, 120], dtype=np.float32) * 0.70
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    depth_vis = np.concatenate(
        [
            np.clip(depth * 255.0 * 1.1, 0, 255),
            np.clip(np.power(depth, 1.3) * 210.0, 0, 255),
            np.clip((1.0 - depth) * 180.0 + 40.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    skin_vis = np.repeat(mask_rgba[:, :, 0:1], 3, axis=-1)
    reef_vis = np.repeat(mask_rgba[:, :, 2:3], 3, axis=-1)

    strip = np.concatenate([raw_rgb, overlay, skin_vis, reef_vis, depth_vis], axis=1)
    debug_out = OUTPUTS_DIR / "builtin_freedive_sample" / "debug_masks.jpg"
    Image.fromarray(strip).save(debug_out, quality=90)
    print("Saved debug masks strip to:", debug_out)


if __name__ == "__main__":
    main()
