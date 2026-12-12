import time
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

from main import app, SAMPLES_DIR, OUTPUTS_DIR
from pipeline import UnderwaterMaskEngine, decode_image_file


def check_overlap(mask_pack: np.ndarray) -> float:
    s = mask_pack[:, :, 0].astype(np.float32) / 255.0
    w = mask_pack[:, :, 1].astype(np.float32) / 255.0
    return float((np.minimum(s, w) > 0.15).mean() * 100.0)


def build_two_divers_scene() -> np.ndarray:
    """Synthesizes a 2-diver buddy scene by placing a mirrored buddy diver in open ocean water."""
    raw = decode_image_file(SAMPLES_DIR / "sample_raw.png").copy()
    # Diver 1 is around x=150..240, y=100..350; open water is around x=310..460, y=120..370
    diver_patch = raw[105:355, 152:242].copy()
    diver_patch_flip = cv2.flip(diver_patch, 1)
    # Feather edges smoothly into open ocean water
    ph, pw = diver_patch_flip.shape[:2]
    alpha = np.ones((ph, pw, 1), dtype=np.float32)
    alpha[:, :10] *= np.linspace(0, 1, 10)[None, :, None]
    alpha[:, -10:] *= np.linspace(1, 0, 10)[None, :, None]
    alpha[:10, :] *= np.linspace(0, 1, 10)[:, None, None]
    alpha[-10:, :] *= np.linspace(1, 0, 10)[:, None, None]
    dst = raw[130 : 130 + ph, 340 : 340 + pw].astype(np.float32)
    raw[130 : 130 + ph, 340 : 340 + pw] = np.clip(diver_patch_flip * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)
    return raw


def build_fish_school_scene() -> np.ndarray:
    """Synthesizes a realistic school of 28 dark/silver fish silhouettes swimming in open water next to a diver."""
    raw = decode_image_file(SAMPLES_DIR / "sample_raw.png").copy()
    rng = np.random.default_rng(42)
    # Draw 28 fish silhouettes (body ellipse + forked tail) in open water region x=290..480, y=120..420
    for _ in range(28):
        cx = int(rng.integers(295, 475))
        cy = int(rng.integers(125, 410))
        rx = int(rng.integers(9, 16))
        ry = int(rng.integers(4, 7))
        # Realistic underwater dark-blue-silver fish body color
        col = (int(rng.integers(12, 28)), int(rng.integers(42, 72)), int(rng.integers(58, 92)))
        cv2.ellipse(raw, (cx, cy), (rx, ry), -12, 0, 360, col, -1, lineType=cv2.LINE_AA)
        tail = np.array([[cx + rx - 2, cy - 1], [cx + rx + 6, cy - ry], [cx + rx + 6, cy + ry]], dtype=np.int32)
        cv2.fillPoly(raw, [tail], col, lineType=cv2.LINE_AA)
    return raw


def build_two_whales_scene() -> np.ndarray:
    """Synthesizes a clean wide 2-whale + 2-diver pelagic scene by horizontally composing the whale photo."""
    whale_candidates = list((OUTPUTS_DIR / "upload_3177f6e1d45c").glob("original.*"))
    if not whale_candidates:
        return None
    raw = decode_image_file(whale_candidates[0], max_edge=1000)
    h, w = raw.shape[:2]
    # Trim social-media corner badges (top 10% and bottom 10%) for a clean pelagic wide frame
    clean = raw[int(h * 0.08) : int(h * 0.92), int(w * 0.05) : int(w * 0.85)]
    mirrored = cv2.flip(clean, 1)
    wide = np.concatenate([clean, mirrored], axis=1)
    # Resize to standard 1200px wide for fast test execution
    wh, ww = wide.shape[:2]
    scale = 1100.0 / ww
    return cv2.resize(wide, (1100, int(round(wh * scale))), interpolation=cv2.INTER_AREA)


def run_all_tests() -> None:
    print("=== 1. Real Underwater Photos: Speed, Accuracy & Bubble Rejection ===")
    engine = UnderwaterMaskEngine()
    engine.ensure_loaded()

    cases = [
        (
            "builtin_freedive_sample",
            SAMPLES_DIR / "sample_raw.png",
            {"skin_min": 0.70, "skin_max": 1.45, "suit_min": 0.75, "suit_max": 1.45, "marine_max": 0.1, "reef_min": 10.0, "reef_max": 24.0, "max_ms": 4000},
        ),
    ]
    for uid, bounds in [
        (
            "upload_3177f6e1d45c",
            {"skin_min": 0.04, "skin_max": 0.35, "suit_min": 0.25, "suit_max": 0.75, "marine_min": 5.5, "reef_max": 0.2, "max_ms": 5000},
        ),
        (
            "upload_3cbdd39474f5",
            {"skin_max": 0.35, "suit_min": 6.0, "marine_max": 0.1, "reef_max": 0.2, "max_ms": 6500},
        ),
    ]:
        for cand in (OUTPUTS_DIR / uid).glob("original.*"):
            cases.append((uid, cand, bounds))
            break

    for name, path, b in cases:
        rgb = decode_image_file(path)
        t0 = time.time()
        res = engine.analyze(rgb)
        ms = int(round((time.time() - t0) * 1000))
        cov = res["diagnostics"]["coverage"]
        ov = check_overlap(res["mask_pack"])
        print(
            f"  [REAL] {name:24s} | {ms:4d}ms | summary='{res['diagnostics']['detected_summary']}' | "
            f"skin={cov['skin_pct']}% suit={cov['suit_pct']}% marine={cov['marine_pct']}% reef={cov['reef_pct']}% | overlap={ov:.3f}%"
        )

        assert ov < 0.25, f"{name}: overlap too high ({ov:.2f}%)"
        assert ms <= b["max_ms"], f"{name}: too slow ({ms}ms)"
        if "skin_min" in b:
            assert cov["skin_pct"] >= b["skin_min"]
        if "skin_max" in b:
            assert cov["skin_pct"] <= b["skin_max"]
        if "suit_min" in b:
            assert cov["suit_pct"] >= b["suit_min"]
        if "suit_max" in b:
            assert cov["suit_pct"] <= b["suit_max"]
        if "marine_min" in b:
            assert cov["marine_pct"] >= b["marine_min"]
        if "marine_max" in b:
            assert cov["marine_pct"] <= b["marine_max"]
        if "reef_min" in b:
            assert cov["reef_pct"] >= b["reef_min"]
        if "reef_max" in b:
            assert cov["reef_pct"] <= b["reef_max"]

    print("\n=== 2. Multi-Diver, Multi-Marine & Fish School Stress Tests ===")
    # Test A: 2 Divers in one frame
    rgb_2d = build_two_divers_scene()
    res_2d = engine.analyze(rgb_2d)
    cov_2d = res_2d["diagnostics"]["coverage"]
    ov_2d = check_overlap(res_2d["mask_pack"])
    print(
        f"  [MULTI-DIVER]  {res_2d['diagnostics']['inference_ms']:4d}ms | "
        f"summary='{res_2d['diagnostics']['detected_summary']}' | skin={cov_2d['skin_pct']}% suit={cov_2d['suit_pct']}% | overlap={ov_2d:.3f}%"
    )
    assert "潜水员×2" in res_2d["diagnostics"]["detected_summary"], f"Expected 2 divers, got {res_2d['diagnostics']['detected_summary']}"
    assert ov_2d < 0.25

    # Test B: Fish School + Diver
    rgb_fs = build_fish_school_scene()
    res_fs = engine.analyze(rgb_fs)
    cov_fs = res_fs["diagnostics"]["coverage"]
    ov_fs = check_overlap(res_fs["mask_pack"])
    print(
        f"  [FISH-SCHOOL]  {res_fs['diagnostics']['inference_ms']:4d}ms | "
        f"summary='{res_fs['diagnostics']['detected_summary']}' | skin={cov_fs['skin_pct']}% marine={cov_fs['marine_pct']}% | overlap={ov_fs:.3f}%"
    )
    assert "鱼群" in res_fs["diagnostics"]["detected_summary"], f"Expected 鱼群, got {res_fs['diagnostics']['detected_summary']}"
    assert cov_fs["marine_pct"] >= 0.7, f"Expected fish school marine_pct >= 0.7%, got {cov_fs['marine_pct']}%"
    assert ov_fs < 0.25

    # Test C: 2 Whales + Diver
    rgb_2w = build_two_whales_scene()
    if rgb_2w is not None:
        res_2w = engine.analyze(rgb_2w)
        cov_2w = res_2w["diagnostics"]["coverage"]
        print(
            f"  [MULTI-MARINE] {res_2w['diagnostics']['inference_ms']:4d}ms | "
            f"summary='{res_2w['diagnostics']['detected_summary']}' | marine={cov_2w['marine_pct']}% | reef={cov_2w['reef_pct']}%"
        )
        assert cov_2w["marine_pct"] >= 8.0, f"Expected >= 8% marine for 2 whales, got {cov_2w['marine_pct']}%"
        assert "×2" in res_2w["diagnostics"]["detected_summary"] or "×3" in res_2w["diagnostics"]["detected_summary"], (
            f"Expected multiple marine animals in summary, got {res_2w['diagnostics']['detected_summary']}"
        )

    print("\n=== 3. FastAPI HTTP Endpoints ===")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    r_sample = client.get("/api/sample")
    assert r_sample.status_code == 200
    s_data = r_sample.json()
    for url in (s_data["rawUrl"], s_data["maskUrl"], s_data["auxUrl"]):
        assert client.get(url).status_code == 200
    with open(SAMPLES_DIR / "sample_raw.png", "rb") as f:
        assert client.post("/api/analyze", files={"file": ("sample_raw.png", f, "image/png")}).status_code == 200
    print("  All HTTP endpoints & static textures -> 200 OK")

    print("\nALL 6 SCENARIO & API TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
