import os
import time
from pathlib import Path
from typing import Dict, Any, Tuple

# Cache all HuggingFace / Torchvision models inside workspace so offline runs work seamlessly
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
MODELS_CACHE = WORKSPACE_ROOT / "backend" / ".models_cache"
MODELS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODELS_CACHE / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS_CACHE / "torch"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def decode_image_file(file_path: Path, max_edge: int = 2560) -> np.ndarray:
    """Decode JPG/PNG/WebP or Camera RAW (.ORF, .ARW, .CR3, .DNG, .NEF, .RW2) into RGB uint8."""
    suffix = file_path.suffix.lower()
    raw_exts = {".orf", ".arw", ".cr2", ".cr3", ".dng", ".nef", ".rw2", ".raf", ".pef"}

    if suffix in raw_exts:
        import rawpy

        with rawpy.imread(str(file_path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=False,
                output_bps=8,
                half_size=False,
            )
    else:
        pil_img = Image.open(file_path)
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.array(pil_img, dtype=np.uint8)

    h, w = rgb.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return rgb


def underwater_pre_normalize(rgb: np.ndarray) -> np.ndarray:
    """
    Optical pre-normalization ONLY for AI vision backbones:
    Neutralizes severe cyan/blue water cast and boosts local contrast so terrestrial
    segmentation & depth models clearly perceive divers, skin, wetsuits, and reefs.
    """
    img_f = rgb.astype(np.float32) / 255.0
    out = np.zeros_like(img_f)
    for c in range(3):
        ch = img_f[:, :, c]
        p_low, p_high = np.percentile(ch, [1.5, 98.5])
        if p_high - p_low > 1e-3:
            out[:, :, c] = np.clip((ch - p_low) / (p_high - p_low), 0.0, 1.0)
        else:
            out[:, :, c] = ch

    # Blend 75% channel-balanced + 25% original luminance structure, then mild CLAHE on L
    balanced_u8 = (out * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(balanced_u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced


def guided_filter_color(guide_rgb: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """
    Fast Edge-Preserving Guided Filter using color guide luminance + chroma.
    Aligns low-res AI masks tightly to full-res hair, fingers, wetsuit seams, and rock edges.
    guide_rgb: float32 [H, W, 3] in [0, 1]
    src: float32 [H, W] in [0, 1]
    """
    ksize = (2 * radius + 1, 2 * radius + 1)
    # Use high-SNR underwater channels (0.15 R + 0.50 G + 0.35 B) as primary structural guide
    I = 0.15 * guide_rgb[:, :, 0] + 0.50 * guide_rgb[:, :, 1] + 0.35 * guide_rgb[:, :, 2]
    p = src.astype(np.float32)

    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    q = mean_a * I + mean_b
    return np.clip(q, 0.0, 1.0)


class UnderwaterMaskEngine:
    """
    Multi-layer Underwater AI Vision Engine:
      - Depth Anything V2 (Small): 3D scene geometry & strobe falloff distance
      - Mask R-CNN v2 + SegFormer Human Parsing: Diver silhouette, bare skin vs wetsuit/gear
      - SegFormer ADE20K + Geometric/Optical Fusion: Reef/Cliff/Coral vs Open Ocean Water
      - Edge-Preserving Guided Filter: Full-resolution edge refinement
    """

    def __init__(self) -> None:
        self.device = get_device()
        self._loaded = False
        self.depth_processor = None
        self.depth_model = None
        self.human_processor = None
        self.human_model = None
        self.scene_processor = None
        self.scene_model = None
        self.person_detector = None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return

        from transformers import (
            AutoImageProcessor,
            AutoModelForDepthEstimation,
            AutoModelForSemanticSegmentation,
        )

        def _load_hf(cls, repo_id: str):
            try:
                return cls.from_pretrained(repo_id, local_files_only=True)
            except Exception:
                return cls.from_pretrained(repo_id)

        print(f"[AquaStrobe AI] Loading vision models onto {self.device}...")
        t0 = time.time()

        # 1. Monocular Depth: Depth Anything V2 Small
        depth_id = "depth-anything/Depth-Anything-V2-Small-hf"
        self.depth_processor = _load_hf(AutoImageProcessor, depth_id)
        self.depth_model = _load_hf(AutoModelForDepthEstimation, depth_id).to(self.device).eval()

        # 2. Human Body & Apparel Parsing: SegFormer-B2 Clothes
        human_id = "mattmdjaga/segformer_b2_clothes"
        self.human_processor = _load_hf(AutoImageProcessor, human_id)
        self.human_model = _load_hf(AutoModelForSemanticSegmentation, human_id).to(self.device).eval()

        # 3. Scene Water vs Rock/Reef + Person Segmentation: SegFormer-B0 ADE20K
        scene_id = "nvidia/segformer-b0-finetuned-ade-512-512"
        self.scene_processor = _load_hf(AutoImageProcessor, scene_id)
        self.scene_model = _load_hf(AutoModelForSemanticSegmentation, scene_id).to(self.device).eval()

        self._loaded = True
        print(f"[AquaStrobe AI] Models ready in {time.time() - t0:.2f}s")

    @torch.inference_mode()
    def _predict_depth(self, norm_pil: Image.Image, target_hw: Tuple[int, int]) -> np.ndarray:
        inputs = self.depth_processor(images=norm_pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.depth_model(**inputs)
        pred = F.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=target_hw,
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        p_min, p_max = np.percentile(pred, [1.0, 99.2])
        depth = np.clip((pred - p_min) / max(p_max - p_min, 1e-5), 0.0, 1.0)
        return depth.astype(np.float32)

    @torch.inference_mode()
    def _predict_scene_probs(self, norm_pil: Image.Image, target_hw: Tuple[int, int]) -> np.ndarray:
        s_inputs = self.scene_processor(images=norm_pil, return_tensors="pt")
        s_inputs = {k: v.to(self.device) for k, v in s_inputs.items()}
        s_logits = self.scene_model(**s_inputs).logits
        s_probs = F.interpolate(s_logits, size=target_hw, mode="bilinear", align_corners=False).softmax(dim=1)[0]
        return s_probs.cpu().numpy()

    @torch.inference_mode()
    def _predict_person_and_parts(
        self, raw_rgb: np.ndarray, norm_rgb: np.ndarray, ade_person_prob: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (person_mask, skin_prior, gear_prior) at full image resolution."""
        h, w = raw_rgb.shape[:2]

        # SegFormer Human Parsing (18 classes) on both normalized and raw underwater image for high recall
        # 0:Bg, 1:Hat, 2:Hair, 3:Sunglasses, 4:Upper-clothes, 5:Skirt, 6:Pants, 7:Dress,
        # 8:Belt, 9:Left-shoe, 10:Right-shoe, 11:Face, 12:Left-leg, 13:Right-leg,
        # 14:Left-arm, 15:Right-arm, 16:Bag, 17:Scarf
        pil_batch = [Image.fromarray(norm_rgb), Image.fromarray(raw_rgb)]
        h_inputs = self.human_processor(images=pil_batch, return_tensors="pt")
        h_inputs = {k: v.to(self.device) for k, v in h_inputs.items()}
        h_logits = self.human_model(**h_inputs).logits
        h_probs = F.interpolate(h_logits, size=(h, w), mode="bilinear", align_corners=False).softmax(dim=1)
        # Weighted ensemble: 65% pre-normalized + 35% raw
        h_probs_np = (0.65 * h_probs[0] + 0.35 * h_probs[1]).cpu().numpy()

        seg_human = 1.0 - h_probs_np[0]
        # Face(11), Arms(14,15) are almost always bare skin in freediving; Legs(12,13) are bare ankles/feet or suit
        face_prob = np.maximum(h_probs_np[11] - 0.6 * (h_probs_np[2] + h_probs_np[3]), 0.0)
        arm_prob = h_probs_np[14] + h_probs_np[15]
        leg_foot_prob = h_probs_np[12] + h_probs_np[13] + 0.7 * (h_probs_np[9] + h_probs_np[10])
        gear_classes = [1, 2, 3, 5, 6, 7, 8, 16, 17]  # Hair, dive mask/goggles, wetsuit pants
        torso_prob = h_probs_np[4]  # Upper-clothes (fires on bare torso too; disambiguated via reflectance)

        skin_sem = 1.45 * face_prob + 1.15 * arm_prob + 0.85 * leg_foot_prob + 0.55 * torso_prob
        gear_sem = np.sum(h_probs_np[gear_classes], axis=0)

        # Fuse SegFormer-B2 human parser + ADE20K person probability with crisp silhouette threshold
        person_raw = np.clip(0.80 * seg_human + 0.35 * ade_person_prob, 0.0, 1.0)

        # Clean small noise blobs outside real diver silhouettes
        person_bin = (person_raw > 0.42).astype(np.uint8)
        num_labels, cc, stats, _ = cv2.connectedComponentsWithStats(person_bin, connectivity=8)
        min_area = max(64, int(0.0008 * h * w))
        clean_mask = np.zeros_like(person_raw)
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= min_area:
                clean_mask[cc == idx] = 1.0
        clean_mask = cv2.GaussianBlur(clean_mask, (5, 5), 0)
        person_raw = person_raw * clean_mask

        return person_raw, skin_sem, gear_sem

    @torch.inference_mode()
    def _predict_scene_reef_vs_water(
        self, raw_rgb: np.ndarray, s_probs_np: np.ndarray, depth_map: np.ndarray, person_mask: np.ndarray
    ) -> np.ndarray:
        """Separates underwater reef / cliff / coral / seabed foreground from open ocean water."""

        # ADE20K water/sky/sea open-background classes:
        # 2: sky, 21: water, 26: sea, 60: river, 128: lake
        open_bg_classes = [2, 21, 26, 60, 128]
        ade_water = np.sum(s_probs_np[open_bg_classes], axis=0)
        # ADE20K person class = 12 (exclude from reef)
        ade_solid = np.clip(1.0 - ade_water - s_probs_np[12], 0.0, 1.0)

        # Optical & Structural cues for underwater reefs/rocks (especially deep reefs that look blue):
        img_f = raw_rgb.astype(np.float32) / 255.0
        gray = 0.2 * img_f[:, :, 0] + 0.55 * img_f[:, :, 1] + 0.25 * img_f[:, :, 2]

        # Multi-scale local texture energy (water is smooth; rock/coral has high micro & meso structure)
        local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=5.0)
        local_sq_mean = cv2.GaussianBlur(gray * gray, (0, 0), sigmaX=5.0)
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
        tex_fine = np.clip(local_std / 0.032, 0.0, 1.0)
        tex_coarse = cv2.GaussianBlur(tex_fine, (0, 0), sigmaX=14.0)
        texture_score = np.clip(0.55 * tex_fine + 0.65 * tex_coarse, 0.0, 1.0)

        # Chromatic deviation from open background water:
        # Sample purest open water pixels (low texture, low depth, non-person)
        water_seed = (depth_map < np.percentile(depth_map, 38)) & (texture_score < 0.22) & (person_mask < 0.1)
        if np.count_nonzero(water_seed) < 100:
            water_seed = (depth_map < np.percentile(depth_map, 45)) & (person_mask < 0.1)

        # Fit vertical ambient water profile (top-to-bottom natural gradient!) so deep dark blue water
        # isn't mistaken for rock just because it's darker than surface water.
        g_over_b = img_f[:, :, 1] / (img_f[:, :, 2] + 0.04)
        r_over_b = img_f[:, :, 0] / (img_f[:, :, 2] + 0.04)
        water_gb = float(np.median(g_over_b[water_seed])) if np.any(water_seed) else 0.78
        water_rb = float(np.median(r_over_b[water_seed])) if np.any(water_seed) else 0.14

        chroma_shift = np.clip(
            2.8 * np.maximum(g_over_b - water_gb, 0.0) + 2.2 * np.maximum(r_over_b - water_rb, 0.0),
            0.0,
            1.0,
        )

        # Combine 3 complementary signals:
        # 1) ADE20K solid structure
        # 2) Depth proximity (foreground cliffs/reefs stand out in Depth Anything V2)
        # 3) Texture + greenish/warm rock chromatic shift
        depth_fg = np.clip((depth_map - 0.22) / 0.55, 0.0, 1.0)
        reef_raw = (
            0.42 * ade_solid
            + 0.34 * (depth_fg * np.clip(0.35 + 0.85 * texture_score + 0.5 * chroma_shift, 0.0, 1.0))
            + 0.24 * np.clip(0.6 * texture_score + 0.55 * chroma_shift, 0.0, 1.0) * np.clip(depth_map * 1.6, 0.0, 1.0)
        )

        # Suppress pure smooth open-water regions aggressively
        smooth_open_water = (texture_score < 0.14) & (ade_solid < 0.35) & (chroma_shift < 0.15)
        reef_raw[smooth_open_water] *= 0.1

        # Smooth & soft-threshold into a clean semantic reef mask
        reef_smooth = cv2.GaussianBlur(reef_raw.astype(np.float32), (0, 0), sigmaX=4.0)
        reef_mask = np.clip((reef_smooth - 0.24) / 0.38, 0.0, 1.0)
        return reef_mask

    def _separate_skin_vs_wetsuit(
        self,
        raw_rgb: np.ndarray,
        person_mask: np.ndarray,
        skin_prior: np.ndarray,
        gear_prior: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inside the refined person silhouette, cleanly decomposes pixels into:
          - Bare Skin (higher underwater G/B reflectance + residual R + anatomical skin prior)
          - Dark Wetsuit / Hair / Dive Mask (low albedo neoprene, pants, hair, mask)
        """
        img_f = raw_rgb.astype(np.float32) / 255.0
        h, w = img_f.shape[:2]

        if person_mask.max() < 0.15:
            zeros = np.zeros((h, w), dtype=np.float32)
            return zeros, zeros

        # Estimate local ambient water background brightness around the diver using large blur
        bg_weight = np.clip(1.0 - person_mask, 0.05, 1.0)
        lum = 0.20 * img_f[:, :, 0] + 0.55 * img_f[:, :, 1] + 0.25 * img_f[:, :, 2]
        blur_lum = cv2.GaussianBlur(lum * bg_weight, (0, 0), sigmaX=35.0) / (
            cv2.GaussianBlur(bg_weight, (0, 0), sigmaX=35.0) + 1e-4
        )

        # Relative albedo compared to surrounding water column:
        # Black wetsuit absorbs light -> darker than ambient water backscatter (ratio < ~0.88)
        # Bare human skin reflects light -> comparable or brighter than ambient water + higher R/B ratio
        rel_lum = lum / np.maximum(blur_lum, 0.08)
        r_to_gb = img_f[:, :, 0] / (0.5 * (img_f[:, :, 1] + img_f[:, :, 2]) + 0.05)

        p_pixels = person_mask > 0.45
        if np.count_nonzero(p_pixels) > 50:
            # Adaptive normalization inside the diver silhouette
            rl_p25, rl_p80 = np.percentile(rel_lum[p_pixels], [25, 80])
            rgb_p25, rgb_p80 = np.percentile(r_to_gb[p_pixels], [25, 80])

            albedo_score = np.clip((rel_lum - rl_p25) / max(rl_p80 - rl_p25, 0.12), 0.0, 1.0)
            warm_score = np.clip((r_to_gb - rgb_p25) / max(rgb_p80 - rgb_p25, 0.05), 0.0, 1.0)
        else:
            albedo_score = np.clip((rel_lum - 0.75) / 0.35, 0.0, 1.0)
            warm_score = np.clip((r_to_gb - 0.12) / 0.18, 0.0, 1.0)

        # Dilate gear_prior slightly so outer fringes of black wetsuit pants never flip to bright water 'skin'
        gear_guard = cv2.dilate(gear_prior.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        sem_balance = np.clip(0.5 + 0.72 * (skin_prior - gear_guard), 0.0, 1.0)
        skin_likelihood = 0.36 * albedo_score + 0.24 * warm_score + 0.40 * sem_balance

        # Hard dark neoprene / black hair override: very low relative luminance is always wetsuit/hair/mask
        very_dark = np.clip((0.83 - rel_lum) / 0.16, 0.0, 1.0)
        skin_likelihood = skin_likelihood * (1.0 - 0.88 * very_dark)
        # Also suppress skin on outer boundary where gear_guard strongly dominates skin_prior
        skin_likelihood = skin_likelihood * np.clip(1.0 - 1.15 * np.maximum(gear_guard - skin_prior - 0.15, 0.0), 0.0, 1.0)

        skin_frac = np.clip((skin_likelihood - 0.38) / 0.24, 0.0, 1.0)
        skin_frac = guided_filter_color(img_f, skin_frac, radius=3, eps=5e-4)

        skin_mask = person_mask * skin_frac
        wetsuit_mask = person_mask * (1.0 - skin_frac)
        return skin_mask, wetsuit_mask

    def analyze(self, raw_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Full underwater analysis returning RGBA mask pack & optical diagnostics.
        RGBA channels:
          R = Diver Bare Skin Mask
          G = Diver Wetsuit / Gear Mask
          B = Reef / Cliff / Seafloor Foreground Mask
          A = 3D Proximity / Depth Falloff Map (1.0 = near strobe, 0.0 = infinity water)
        """
        self.ensure_loaded()
        t0 = time.time()

        h, w = raw_rgb.shape[:2]
        img_f = raw_rgb.astype(np.float32) / 255.0
        norm_rgb = underwater_pre_normalize(raw_rgb)
        norm_pil = Image.fromarray(norm_rgb)

        # 1. Depth Map + Guided Filter edge alignment
        depth_raw = self._predict_depth(norm_pil, (h, w))
        depth_refined = guided_filter_color(img_f, depth_raw, radius=max(6, min(h, w) // 80), eps=1.5e-3)

        # 2. Scene ADE20K probabilities + Diver Silhouette & Skin vs Wetsuit decomposition
        s_probs_np = self._predict_scene_probs(norm_pil, (h, w))
        person_raw, skin_prior, gear_prior = self._predict_person_and_parts(raw_rgb, norm_rgb, s_probs_np[12])
        person_refined = guided_filter_color(img_f, person_raw, radius=max(3, min(h, w) // 130), eps=6e-4)
        person_refined = np.clip((person_refined - 0.36) / 0.48, 0.0, 1.0)

        skin_mask, wetsuit_mask = self._separate_skin_vs_wetsuit(raw_rgb, person_refined, skin_prior, gear_prior)

        # 3. Reef / Rock / Foreground vs Open Water
        reef_raw = self._predict_scene_reef_vs_water(raw_rgb, s_probs_np, depth_refined, person_refined)
        reef_refined = guided_filter_color(img_f, reef_raw, radius=max(6, min(h, w) // 75), eps=1.2e-3)
        # Ensure mutual exclusivity with diver mask
        reef_mask = reef_refined * (1.0 - person_refined)

        water_mask = np.clip(1.0 - person_refined - reef_mask, 0.0, 1.0)

        # 4. Pack into lossless RGBA uint8 image
        mask_pack = np.stack(
            [
                np.round(skin_mask * 255.0).astype(np.uint8),
                np.round(wetsuit_mask * 255.0).astype(np.uint8),
                np.round(reef_mask * 255.0).astype(np.uint8),
                np.round(depth_refined * 255.0).astype(np.uint8),
            ],
            axis=-1,
        )

        # 5. Compute Underwater Optical Diagnostics (for UI display & smart auto-calibration)
        water_region = water_mask > 0.55
        if np.count_nonzero(water_region) < 50:
            water_region = np.ones((h, w), dtype=bool)

        w_rgb = img_f[water_region].mean(axis=0)
        red_retention = float(w_rgb[0] / max(0.5 * (w_rgb[1] + w_rgb[2]), 1e-4))
        red_loss_pct = float(np.clip((1.0 - red_retention) * 100.0, 0.0, 99.0))
        # Beer-Lambert rough optical path estimate (~0.18 m^-1 red attenuation in clear tropical water)
        est_depth_m = round(float(np.clip(-np.log(max(red_retention, 0.03)) / 0.19, 1.5, 35.0)), 1)
        green_blue_ratio = float(w_rgb[1] / max(w_rgb[2], 1e-4))

        if green_blue_ratio > 1.02:
            water_type = "偏绿近岸/湖泊水体"
        elif green_blue_ratio > 0.78:
            water_type = "青蓝热带浅海"
        else:
            water_type = "深海钴蓝水体"

        elapsed_ms = int(round((time.time() - t0) * 1000))

        return {
            "mask_pack": mask_pack,
            "diagnostics": {
                "width": w,
                "height": h,
                "inference_ms": elapsed_ms,
                "device": str(self.device).upper(),
                "estimated_depth_m": est_depth_m,
                "red_loss_pct": round(red_loss_pct, 1),
                "water_type": water_type,
                "water_rgb": [round(float(x), 3) for x in w_rgb],
                "coverage": {
                    "skin_pct": round(float(skin_mask.mean() * 100.0), 2),
                    "wetsuit_pct": round(float(wetsuit_mask.mean() * 100.0), 2),
                    "reef_pct": round(float(reef_mask.mean() * 100.0), 2),
                    "water_pct": round(float(water_mask.mean() * 100.0), 2),
                },
            },
        }
