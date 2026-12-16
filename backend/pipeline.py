import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

_HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = _HERE.parent if _HERE.name == "backend" else _HERE
MODELS_CACHE = (
    WORKSPACE_ROOT / "backend" / ".models_cache"
    if (WORKSPACE_ROOT / "backend").exists()
    else WORKSPACE_ROOT / ".models_cache"
)
MODELS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODELS_CACHE / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS_CACHE / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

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


def decode_image_file(file_path: Path, max_edge: int = 2200) -> np.ndarray:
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
    """Optical pre-normalization for AI vision backbones to neutralize severe cyan/blue water cast."""
    img_f = rgb.astype(np.float32) / 255.0
    out = np.zeros_like(img_f)
    for c in range(3):
        ch = img_f[:, :, c]
        p_low, p_high = np.percentile(ch, [1.5, 98.5])
        if p_high - p_low > 1e-3:
            out[:, :, c] = np.clip((ch - p_low) / (p_high - p_low), 0.0, 1.0)
        else:
            out[:, :, c] = ch

    balanced_u8 = (out * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(balanced_u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def guided_filter_color(guide_rgb: np.ndarray, src: np.ndarray, radius: int = 6, eps: float = 1e-3) -> np.ndarray:
    """Fast Edge-Preserving Guided Filter (He & Sun 2015): computes coefficients at 1/2 scale on large images."""
    h, w = src.shape[:2]
    I = 0.18 * guide_rgb[:, :, 0] + 0.52 * guide_rgb[:, :, 1] + 0.30 * guide_rgb[:, :, 2]
    p = src.astype(np.float32)

    if max(h, w) > 900:
        sw, sh = max(1, w // 2), max(1, h // 2)
        I_s = cv2.resize(I, (sw, sh), interpolation=cv2.INTER_AREA)
        p_s = cv2.resize(p, (sw, sh), interpolation=cv2.INTER_AREA)
        r_s = max(2, radius // 2)
        ksize = (2 * r_s + 1, 2 * r_s + 1)
    else:
        I_s, p_s = I, p
        ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(I_s, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_s, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(I_s * p_s, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I_s * I_s, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    if max(h, w) > 900:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

    return np.clip(mean_a * I + mean_b, 0.0, 1.0)


def rotate_img_90s(arr: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(arr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return arr


def unrotate_img_90s(arr: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(arr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    return arr


# ImageNet-1K Marine Species Class Indices
IMAGENET_WHALE_DOLPHIN = {147, 148, 149, 150}
IMAGENET_SHARK_RAY = {2, 3, 4, 5, 6}
IMAGENET_TURTLE = {33, 34, 35, 36, 37}
IMAGENET_FISH_INVERT = {
    0, 1, 107, 108, 115, 116, 118, 119, 120, 121, 122, 123, 124,
    389, 390, 391, 392, 393, 394, 395, 396, 397,
}
IMAGENET_ALL_MARINE = IMAGENET_WHALE_DOLPHIN | IMAGENET_SHARK_RAY | IMAGENET_TURTLE | IMAGENET_FISH_INVERT


class UnderwaterMaskEngine:
    """
    Fast, 100%-Offline 5-Layer Semantic & 3D Depth Underwater Engine (v2):
      - Layer 1: Diver Bare Skin (裸露皮肤)
      - Layer 2: Diver Any-Color Wetsuit / Swimsuit / Mask / Long Fins (任意颜色潜服与潜具)
      - Layer 3: Marine Life — Whales, Sharks, Sea Turtles, Rays, Fish (海洋生物独立层)
      - Layer 4: Coral Reef / Underwater Cliff / Rock (珊瑚礁与海底岩石地形)
      - Layer 5: Open Ocean Water + 3D Strobe Falloff Depth Map (背景水体与景深衰减)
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
        self.marine_clf = None
        self.marine_preprocess = None
        self.yoloe_model = None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return

        from transformers import (
            AutoImageProcessor,
            AutoModelForDepthEstimation,
            AutoModelForSemanticSegmentation,
        )
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

        def _load_hf(cls, repo_id: str):
            try:
                return cls.from_pretrained(repo_id, local_files_only=True)
            except Exception:
                return cls.from_pretrained(repo_id)

        print(f"[AquaStrobe AI v7] Loading 5-layer models + YOLOE open-vocab instance seg onto {self.device}...")
        t0 = time.time()

        depth_id = "depth-anything/Depth-Anything-V2-Small-hf"
        self.depth_processor = _load_hf(AutoImageProcessor, depth_id)
        self.depth_model = _load_hf(AutoModelForDepthEstimation, depth_id).to(self.device).eval()

        human_id = "mattmdjaga/segformer_b2_clothes"
        self.human_processor = _load_hf(AutoImageProcessor, human_id)
        self.human_model = _load_hf(AutoModelForSemanticSegmentation, human_id).to(self.device).eval()

        scene_id = "nvidia/segformer-b0-finetuned-ade-512-512"
        self.scene_processor = _load_hf(AutoImageProcessor, scene_id)
        self.scene_model = _load_hf(AutoModelForSemanticSegmentation, scene_id).to(self.device).eval()

        m_weights = MobileNet_V3_Large_Weights.DEFAULT
        self.marine_clf = mobilenet_v3_large(weights=m_weights).to(self.device).eval()
        self.marine_preprocess = m_weights.transforms()

        yoloe_candidates = [
            MODELS_CACHE / "yoloe-11s-seg-pf.pt",
            WORKSPACE_ROOT / "backend" / ".models_cache" / "yoloe-11s-seg-pf.pt",
            WORKSPACE_ROOT / ".models_cache" / "yoloe-11s-seg-pf.pt",
            WORKSPACE_ROOT / "yoloe-11s-seg-pf.pt",
            _HERE / "yoloe-11s-seg-pf.pt",
        ]
        yoloe_path = next((p for p in yoloe_candidates if p.exists()), None)
        if yoloe_path is not None:
            os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_CACHE))
            from ultralytics import YOLOE
            self.yoloe_model = YOLOE(str(yoloe_path))
            # Keep YOLOE on CPU when MPS has unsupported ops, or device if supported
            self.yoloe_device = "cpu" if str(self.device) == "cpu" else str(self.device)
        else:
            self.yoloe_model = None
            self.yoloe_device = "cpu"

        self._loaded = True
        print(f"[AquaStrobe AI v7] Ready in {time.time() - t0:.2f}s")

    def _predict_yoloe_instances(
        self, raw_rgb: np.ndarray, ade_terrain: np.ndarray, ui_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int, List[str]]:
        """
        Open-vocabulary pixel-accurate instance segmentation via YOLOE-11s-seg-pf (26.7MB, ~110ms):
        Directly segments individual fish, fish schools, sharks, whales, turtles, rays & divers
        with true pixel-level contours (eliminating inverted water-gap heuristics and rectangular crop boxes!).
        """
        h, w = raw_rgb.shape[:2]
        empty = np.zeros((h, w), dtype=np.float32)
        if self.yoloe_model is None:
            return empty, empty.copy(), 0, []

        MARINE_KW = (
            "fish", "shark", "whale", "dolphin", "manta", "stingray", "turtle", "tortoise",
            "jellyfish", "octopus", "squid", "crab", "lobster", "dugong", "manatee",
            "eel", "seahorse", "starfish", "salmon", "tuna", "trout", "herring",
            "sardine", "mackerel", "barracuda", "carp", "snapper", "grouper",
            "marine mammal", "sea animal", "creature",
        )
        MARINE_BAN = (
            "boat", "net", "pole", "market", "man", "bowl", "pond", "dish", "plate",
            "food", "hook", "rod", "village", "array", "tray", "spray", "crayon",
            "gray", "portrait", "x-ray", "seal",
        )
        PERSON_KW = ("person", "diver", "swimmer", "human", "wetsuit", "swimwear", "bikini", "scuba", "snorkeler")

        res = self.yoloe_model.predict(
            raw_rgb[:, :, ::-1],
            conf=0.05,
            iou=0.65,
            max_det=150,
            imgsz=640,
            device=self.yoloe_device,
            verbose=False,
        )[0]

        marine_mask = np.zeros((h, w), dtype=np.float32)
        person_mask = np.zeros((h, w), dtype=np.float32)
        marine_count = 0
        species_set: List[str] = []

        if res.masks is None or res.boxes is None:
            return marine_mask, person_mask, 0, []

        masks_np = res.masks.data.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()

        # Pass 1: collect all person detections first so overlapping marine hallucinations (e.g. snorkeler torso -> whale shark) are suppressed
        # Also count confident fish detections to distinguish dense fish schools (allow low-conf fish >= 0.08) from sparse scenes (require >= 0.22)
        confident_marine_hits = 0
        for cid, conf in zip(cls_ids, confs):
            lbl = str(self.yoloe_model.names[cid]).lower()
            if any(k in lbl for k in MARINE_KW) and not any(b in lbl for b in MARINE_BAN) and conf >= 0.18:
                confident_marine_hits += 1
        min_marine_conf = 0.07 if confident_marine_hits >= 5 else 0.24

        for idx, (cid, conf, box) in enumerate(zip(cls_ids, confs, boxes_xyxy)):
            lbl = str(self.yoloe_model.names[cid]).lower()
            is_person = any(k in lbl for k in PERSON_KW) and ("fisherman" not in lbl)
            if not is_person or conf < 0.22:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if self._is_corner_ui_badge(x1, y1, bw, bh, w, h):
                continue
            if max(bw, bh) / float(max(min(bw, bh), 1)) > 8.0:
                continue
            m_r = cv2.resize(masks_np[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if np.any(ui_mask):
                m_r = m_r * (~ui_mask).astype(np.float32)
            if int((m_r > 0.45).sum()) >= 35:
                person_mask = np.maximum(person_mask, m_r)

        img_f_y = raw_rgb.astype(np.float32) / 255.0
        lum_y = 0.18 * img_f_y[:, :, 0] + 0.54 * img_f_y[:, :, 1] + 0.28 * img_f_y[:, :, 2]

        for idx, (cid, conf, box) in enumerate(zip(cls_ids, confs, boxes_xyxy)):
            lbl = str(self.yoloe_model.names[cid]).lower()
            is_marine = any(k in lbl for k in MARINE_KW) and not any(b in lbl for b in MARINE_BAN)
            if not is_marine or conf < min_marine_conf:
                continue

            x1, y1, x2, y2 = [int(v) for v in box]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if self._is_corner_ui_badge(x1, y1, bw, bh, w, h):
                continue
            # Reject ultra-thin video progress-bar / scanline UI strips (aspect > 8)
            if max(bw, bh) / float(max(min(bw, bh), 1)) > 8.0:
                continue

            m_r = cv2.resize(masks_np[idx].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if np.any(ui_mask):
                m_r = m_r * (~ui_mask).astype(np.float32)
            m_bin = m_r > 0.45
            m_area = int(m_bin.sum())
            if m_area < 35:
                continue

            # Reject marine hallucinations overlapping an already detected diver/snorkeler
            if float((person_mask[m_bin] > 0.35).mean()) > 0.30:
                continue
            # Reject small bright circular bokeh / air bubbles mislabeled as fish
            if m_area < int(0.012 * h * w) and conf < 0.45 and float(lum_y[m_bin].mean()) > 0.65:
                continue

            # Reject rocky cliffs/reefs mislabeled as marine (allow bottom-resting turtles/rays/creatures up to terr=0.88)
            is_benthic_animal = any(k in lbl for k in ("turtle", "tortoise", "ray", "manta", "manatee", "creature", "octopus"))
            terr_limit = 0.88 if is_benthic_animal else 0.52
            if float(ade_terrain[m_bin].mean()) > terr_limit:
                continue
            marine_mask = np.maximum(marine_mask, m_r)
            marine_count += 1
            if "shark" in lbl:
                sp = "鲨鱼"
            elif "whale" in lbl or "dolphin" in lbl:
                sp = "鲸豚"
            elif "turtle" in lbl:
                sp = "海龟"
            elif "ray" in lbl or "manta" in lbl:
                sp = "蝠鲼/鳐鱼"
            else:
                sp = "鱼群"
            if sp not in species_set:
                species_set.append(sp)

        return marine_mask, person_mask, marine_count, species_set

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
        return np.clip((pred - p_min) / max(p_max - p_min, 1e-5), 0.0, 1.0).astype(np.float32)

    @torch.inference_mode()
    def _predict_ade_groups(
        self, norm_pil: Image.Image, target_hw: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Groups 150 ADE20K classes into 5 channels at 128x128 BEFORE upsampling (~5x faster, 30x less RAM)."""
        s_inputs = self.scene_processor(images=norm_pil, return_tensors="pt")
        s_inputs = {k: v.to(self.device) for k, v in s_inputs.items()}
        probs_small = self.scene_model(**s_inputs).logits.softmax(dim=1)  # [1, 150, 128, 128]

        water_s = probs_small[:, [2, 21, 26, 60, 128]].sum(dim=1, keepdim=True)
        ripple_s = probs_small[:, [0, 1, 3, 5, 14, 38]].sum(dim=1, keepdim=True)
        terrain_s = probs_small[:, [9, 13, 16, 17, 34, 46, 66, 68, 94]].sum(dim=1, keepdim=True)
        person_s = probs_small[:, [12]]
        animal_s = probs_small[:, [126]]

        grouped_5 = torch.cat([water_s, ripple_s, terrain_s, person_s, animal_s], dim=1)
        up_5 = F.interpolate(grouped_5, size=target_hw, mode="bilinear", align_corners=False)[0].cpu().numpy()
        return up_5[0], up_5[1], up_5[2], up_5[3], up_5[4]

    @torch.inference_mode()
    def _predict_global_human_fg(self, norm_rgb: np.ndarray) -> np.ndarray:
        """Single fast 384x384 SegFormer-B2 pass globally (~8x faster than 3x 512x512)."""
        h, w = norm_rgb.shape[:2]
        # Dual-orientation (0 + 180) batched pass so upside-down / head-down freedivers are detected too
        img0 = Image.fromarray(norm_rgb)
        img180 = Image.fromarray(np.ascontiguousarray(norm_rgb[::-1, ::-1]))
        inputs = self.human_processor(
            images=[img0, img180], size={"height": 384, "width": 384}, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        probs = self.human_model(**inputs).logits.softmax(dim=1)
        fg0_s = 1.0 - probs[0:1, 0:1]
        # At 180°, ONLY harvest genuine human limbs/shoes/face (classes 9,10,11,12,13,14,15) so upside-down whales/fish never trigger 'dress'!
        fg180_limbs_s = probs[1:2, [9, 10, 11, 12, 13, 14, 15]].sum(dim=1, keepdim=True)
        both = F.interpolate(torch.cat([fg0_s, fg180_limbs_s], dim=0), size=(h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        fg0 = both[0]
        fg180 = both[1][::-1, ::-1]
        return np.clip(np.maximum(fg0, fg180 * 1.25), 0.0, 1.0).astype(np.float32)

    @torch.inference_mode()
    def _classify_marine_batch(self, crop_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[float, str]]:
        """Batch-classifies multiple entity crops in ONE MobileNetV3-Large forward pass (~20ms total!)."""
        if not crop_pairs:
            return []

        tensors = []
        for raw_c, norm_c in crop_pairs:
            tensors.append(self.marine_preprocess(Image.fromarray(raw_c)))
            tensors.append(self.marine_preprocess(Image.fromarray(norm_c)))
        batch = torch.stack(tensors, dim=0).to(self.device)
        all_probs = self.marine_clf(batch).softmax(dim=1).cpu().numpy()

        results: List[Tuple[float, str]] = []
        for i in range(len(crop_pairs)):
            probs = 0.5 * (all_probs[2 * i] + all_probs[2 * i + 1])
            p_whale = float(sum(probs[k] for k in IMAGENET_WHALE_DOLPHIN))
            p_shark = float(sum(probs[k] for k in IMAGENET_SHARK_RAY))
            p_turtle = float(sum(probs[k] for k in IMAGENET_TURTLE))
            p_fish = float(sum(probs[k] for k in IMAGENET_FISH_INVERT))
            # ImageNet coral reef (973), cliff (972), brain coral (109), promontory (976)
            p_reef = float(probs[973] + probs[972] + probs[109] + probs[976])
            total_marine = p_whale + p_shark + p_turtle + p_fish
            if p_reef > total_marine * 0.65:
                total_marine *= 0.12

            best_idx = max(IMAGENET_ALL_MARINE, key=lambda k: float(probs[k]))
            if p_whale >= 0.05 and p_shark >= 0.05:
                best_species = "鲸/大型海洋生物"
            elif best_idx in IMAGENET_WHALE_DOLPHIN:
                best_species = "鲸豚"
            elif best_idx in IMAGENET_TURTLE:
                best_species = "海龟"
            elif best_idx in {5, 6}:
                best_species = "蝠鲼/鳐鱼"
            elif best_idx in {2, 3, 4}:
                best_species = "鲨鱼"
            else:
                best_species = "海洋生物"
            results.append((total_marine, best_species))
        return results

    @torch.inference_mode()
    def _evaluate_crop_anatomy(
        self,
        raw_crop: np.ndarray,
        norm_crop: np.ndarray,
        candidate_angles: List[int],
        marine_prob: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Fast 384x384 orientation-aware SegFormer-B2-Clothes with early-exit:
          - Runs 1 normalized image at 384x384 (~4.5x faster per angle).
          - Early-exits after 0° if clearly upright human diver OR high-confidence marine animal!
        """
        ch, cw = raw_crop.shape[:2]
        best_res: Dict[str, Any] = {"score": -1e9}

        for idx_a, angle in enumerate(candidate_angles):
            n_rot = rotate_img_90s(norm_crop, angle)
            inputs = self.human_processor(
                images=Image.fromarray(n_rot), size={"height": 384, "width": 384}, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            hp_small = self.human_model(**inputs).logits.softmax(dim=1)[0].cpu().numpy()  # [18, 96, 96]
            sh = hp_small.shape[1]

            fg_s = (1.0 - hp_small[0]) > 0.35
            if np.count_nonzero(fg_s) < 8:
                continue

            face_m = float(hp_small[11][fg_s].mean())
            arms_m = float((hp_small[14] + hp_small[15])[fg_s].mean())
            legs_m = float((hp_small[12] + hp_small[13])[fg_s].mean())
            shoes_m = float((hp_small[9] + hp_small[10])[fg_s].mean())
            anatomy_sum = face_m + arms_m + legs_m + shoes_m

            y_grid = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
            head_map = hp_small[2] + hp_small[3] + hp_small[11]
            lower_map = hp_small[6] + hp_small[9] + hp_small[10] + hp_small[12] + hp_small[13]
            head_y = float((head_map * y_grid).sum()) / float(head_map.sum() + 1e-4)
            lower_y = float((lower_map * y_grid).sum()) / float(lower_map.sum() + 1e-4)
            upright_delta = (lower_y - head_y) if (head_map.sum() > 2.0 and lower_map.sum() > 2.0) else 0.0

            orient_score = anatomy_sum * 2.2 + upright_delta * 0.65

            if orient_score > best_res["score"]:
                best_res = {
                    "score": orient_score,
                    "angle": angle,
                    "hp_small": hp_small,
                    "face_mean": face_m,
                    "arms_mean": arms_m,
                    "legs_mean": legs_m,
                    "shoes_mean": shoes_m,
                    "anatomy_sum": anatomy_sum,
                    "upright_delta": upright_delta,
                }

            # Early-exit after 0° when clearly upright diver OR clearly non-human marine animal
            if idx_a == 0 and angle == 0:
                if anatomy_sum >= 0.12 and upright_delta >= 0.12:
                    break
                if marine_prob >= 0.35 and anatomy_sum < 0.035:
                    break

        if "hp_small" in best_res:
            ang = best_res["angle"]
            hp_s = best_res.pop("hp_small")
            unrot_s = np.stack([unrotate_img_90s(hp_s[c], ang) for c in range(18)], axis=0)
            best_res["probs"] = np.stack(
                [cv2.resize(unrot_s[c], (cw, ch), interpolation=cv2.INTER_LINEAR) for c in range(18)], axis=0
            )

        return best_res

    def _is_corner_ui_badge(self, x: int, y: int, bw: int, bh: int, w: int, h: int) -> bool:
        """Filters social-media screenshot corner badges like '2/3', 'X' close, or mute speaker icons."""
        area_ratio = (bw * bh) / float(max(w * h, 1))
        if area_ratio > 0.035:
            return False
        cx, cy = (x + 0.5 * bw) / w, (y + 0.5 * bh) / h
        return (cx < 0.16 or cx > 0.84) and (cy < 0.20 or cy > 0.84)

    def _detect_ui_letterbox_mask(self, img_f: np.ndarray) -> np.ndarray:
        """
        Detects pure-black mobile screenshot / video player letterbox bars at top, bottom, left, right
        so player chrome ('00:15 / 00:21', black bars, corner 'X' buttons) never leaks into marine/reef masks!
        """
        h, w = img_f.shape[:2]
        lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        ui_mask = np.zeros((h, w), dtype=bool)

        row_med = np.median(lum, axis=1)
        row_p75 = np.percentile(lum, 75, axis=1)
        is_black_row = (row_med < 0.04) & (row_p75 < 0.07)

        # Top black bar (contiguous from y=0)
        top_end = 0
        max_bar_h = int(h * 0.22)
        while top_end < max_bar_h and is_black_row[top_end]:
            top_end += 1
        if top_end >= 6:
            ui_mask[: min(h, top_end + 4), :] = True

        # Bottom black bar (contiguous from y=h-1)
        bot_start = h
        while bot_start > h - max_bar_h and is_black_row[bot_start - 1]:
            bot_start -= 1
        if h - bot_start >= 6:
            ui_mask[max(0, bot_start - 4) :, :] = True

        # Left/Right black pillars (contiguous from x=0 / x=w-1)
        col_med = np.median(lum, axis=0)
        col_p85 = np.percentile(lum, 85, axis=0)
        is_black_col = (col_med < 0.035) & (col_p85 < 0.08)
        max_bar_w = int(w * 0.20)
        left_end = 0
        while left_end < max_bar_w and is_black_col[left_end]:
            left_end += 1
        if left_end >= 6:
            ui_mask[:, : min(w, left_end + 4)] = True

        right_start = w
        while right_start > w - max_bar_w and is_black_col[right_start - 1]:
            right_start -= 1
        if w - right_start >= 6:
            ui_mask[:, max(0, right_start - 4) :] = True

        return ui_mask

    def _compute_water_deviation(self, img_f: np.ndarray, water_seed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fast 1/4-scale smooth open-water background estimation returning (water_dev, bg_water)."""
        h, w = img_f.shape[:2]
        sw, sh = max(32, w // 4), max(32, h // 4)
        img_s = cv2.resize(img_f, (sw, sh), interpolation=cv2.INTER_AREA)
        w_s = cv2.resize(water_seed.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) + 0.02
        sigma_s = max(6.0, min(sh, sw) * 0.08)
        denom = cv2.GaussianBlur(w_s, (0, 0), sigmaX=sigma_s)[:, :, None] + 1e-4
        bg_s = cv2.GaussianBlur(img_s * w_s[:, :, None], (0, 0), sigmaX=sigma_s) / denom
        bg_water = cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.linalg.norm(img_f - bg_water, axis=-1).astype(np.float32), bg_water.astype(np.float32)

    def _detect_fish_schools(
        self,
        raw_rgb: np.ndarray,
        norm_rgb: np.ndarray,
        img_f: np.ndarray,
        bg_water: np.ndarray,
        water_dev: np.ndarray,
        occupied_mask: np.ndarray,
        ade_terrain: np.ndarray,
        ade_ripple_noise: np.ndarray,
        ui_mask: np.ndarray,
        bubble_density_map: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        """
        Two-Scale Fish School Detector (Jackfish Tornados, Sardine Runs, Reef Fish Clusters):
          - Scale A: Individual foreground/mid-ground fish (dark silhouettes, silver-metallic reflective fish, warm reef fish)
          - Scale B: Dense swirling fish walls / baitballs in open water (rich local fish-scale texture verified by MobileNetV3)
        Strictly rejects phone letterbox UI bars, bright white air-bubble curtains, divers, and coral reefs!
        """
        h, w = img_f.shape[:2]
        # Exclude occupied divers/whales, UI letterbox, and clear coral reef/surface ripples
        free_water = (
            (~ui_mask)
            & (occupied_mask < 0.25)
            & (ade_terrain < 0.35)
            & (ade_ripple_noise < 0.35)
        )

        img_lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        bg_lum = 0.18 * bg_water[:, :, 0] + 0.54 * bg_water[:, :, 1] + 0.28 * bg_water[:, :, 2]
        lum_diff = img_lum - bg_lum
        red_excess = img_f[:, :, 0] - bg_water[:, :, 0]

        # Color saturation comparison: silver metallic fish flanks are more neutral/less cyan-saturated than water
        c_max = np.maximum(np.maximum(img_f[:, :, 0], img_f[:, :, 1]), img_f[:, :, 2])
        c_min = np.minimum(np.minimum(img_f[:, :, 0], img_f[:, :, 1]), img_f[:, :, 2])
        img_sat = (c_max - c_min) / np.maximum(c_max, 0.08)
        b_max = np.maximum(np.maximum(bg_water[:, :, 0], bg_water[:, :, 1]), bg_water[:, :, 2])
        b_min = np.minimum(np.minimum(bg_water[:, :, 0], bg_water[:, :, 1]), bg_water[:, :, 2])
        bg_sat = (b_max - b_min) / np.maximum(b_max, 0.08)

        # Exclude rocky/coral cliff halos (35px) from fish candidates so branched coral tips never mimic fish!
        terrain_halo = cv2.dilate(
            (ade_terrain > 0.22).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)),
        )
        # Scale-invariant air-bubble detector for fish schools: rejects bright white bubble clouds in dark water without rejecting bright sunlit jackfish!
        bright_bubble_field = (
            (lum_diff > 0.14)
            & (img_lum > bg_lum * 1.45)
            & (img_f[:, :, 2] >= img_f[:, :, 0] - 0.02)
        )
        school_bubble_map = cv2.GaussianBlur(
            bright_bubble_field.astype(np.float32), (0, 0), sigmaX=max(12.0, min(h, w) * 0.025)
        )

        # 1) Dark fish silhouettes (jackfish backs, distant sardines — strictly darker than ambient water, outside cliff halos)
        dark_fish = (
            (img_lum < bg_lum * 0.72)
            & (lum_diff < -0.06)
            & (water_dev > 0.075)
            & (terrain_halo == 0)
        )
        # 2) Silver metallic reflective fish bodies (jackfish/sardine flanks: brighter or lower saturation than cyan water, NOT rock/bubbles!)
        silver_fish = (
            (water_dev > 0.085)
            & (red_excess > 0.042)
            & (img_sat < bg_sat * 0.84)
            & (terrain_halo == 0)
            & (school_bubble_map < 0.028)
        )
        # 3) Warm colorful reef fish (small orange anthias, yellow tangs — strictly OUTSIDE coral/rock terrain halos!)
        colorful_fish = (
            (img_f[:, :, 0] > img_f[:, :, 2] + 0.04)
            & (red_excess > 0.09)
            & (water_dev > 0.09)
            & (terrain_halo == 0)
        )

        # Exclude bright sunlit water surface (Snell's window) at top 30% so waves never trigger fish schools!
        ys_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        surface_glare = (ys_norm < 0.32) & (img_lum > 0.62) & (img_f[:, :, 2] >= img_f[:, :, 0] - 0.04)
        fish_cand = (dark_fish | silver_fish | colorful_fish) & free_water & (~surface_glare)

        # Clean 1px sensor noise
        fish_u8 = cv2.morphologyEx(
            fish_cand.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        n_f, f_cc, f_stats, _ = cv2.connectedComponentsWithStats(fish_u8, connectivity=8)

        min_fish_px = max(14, int(0.00004 * h * w))
        # Individual reef/pelagic fish blobs (cap at 2.5% so large branched corals are never mistaken for a fish!)
        max_fish_px = int(0.025 * h * w)
        valid_fish = np.zeros((h, w), dtype=np.uint8)
        fish_centroids: List[Tuple[int, int]] = []

        for fi in range(1, n_f):
            fx, fy, fbw, fbh, farea = f_stats[fi]
            if farea < min_fish_px or farea > max_fish_px:
                continue
            if self._is_corner_ui_badge(fx, fy, fbw, fbh, w, h):
                continue
            # Reject extreme thin scanline / UI progress-bar artifacts (aspect > 9)
            aspect = max(fbw, fbh) / float(max(min(fbw, fbh), 1))
            if aspect > 9.0:
                continue
            valid_fish[f_cc == fi] = 1
            fish_centroids.append((fx + fbw // 2, fy + fbh // 2))

        # Scale B: Dense swirling fish-wall texture (hundreds of overlapping jackfish/sardines forming a mass)
        sw, sh = max(64, w // 2), max(64, h // 2)
        lum_s = cv2.resize(img_lum, (sw, sh), interpolation=cv2.INTER_AREA)
        lm = cv2.GaussianBlur(lum_s, (0, 0), sigmaX=4.5)
        lstd = np.sqrt(np.maximum(cv2.GaussianBlur(lum_s * lum_s, (0, 0), sigmaX=4.5) - lm * lm, 0.0))
        lstd_full = cv2.resize(lstd, (w, h), interpolation=cv2.INTER_LINEAR)
        # Dense swirling fish wall: strong local fish-scale texture in open water (strictly away from coral/rock cliff edges!)
        terrain_halo = cv2.dilate(
            (ade_terrain > 0.28).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
        )
        wall_seed = (
            (lstd_full > 0.024)
            & ((water_dev > 0.045) | (lstd_full > 0.038))
            & free_water
            & (terrain_halo == 0)
            & (~surface_glare)
            & (school_bubble_map < 0.028)
        ).astype(np.uint8)
        wall_seed = cv2.morphologyEx(
            wall_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        )
        wall_seed = cv2.morphologyEx(
            wall_seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )

        # Combine Scale A (individual fish) + Scale B (dense fish wall) for spatial school clustering
        combined_seed = np.maximum(valid_fish, wall_seed)
        if int(combined_seed.sum()) < max(120, int(0.0015 * h * w)) and len(fish_centroids) < 4:
            return np.zeros((h, w), dtype=np.float32), 0

        cluster_r = max(18, int(round(min(h, w) * 0.055)) | 1)
        cluster_bin = cv2.dilate(combined_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cluster_r, cluster_r)))
        n_cl, cl_cc, cl_stats, _ = cv2.connectedComponentsWithStats(cluster_bin, connectivity=8)

        cand_clusters: List[Dict[str, Any]] = []
        for ci in range(1, n_cl):
            cx, cy, cbw, cbh, carea = cl_stats[ci]
            if self._is_corner_ui_badge(cx, cy, cbw, cbh, w, h):
                continue
            cl_mask = cl_cc == ci
            fish_in_cl = sum(1 for (px, py) in fish_centroids if cl_mask[py, px])
            wall_px = int((wall_seed & cl_mask).sum())
            if fish_in_cl < 4:
                continue
            px1, py1 = max(0, cx - 12), max(0, cy - 12)
            px2, py2 = min(w, cx + cbw + 12), min(h, cy + cbh + 12)
            bubble_density = float(bright_bubble_field[py1:py2, px1:px2].mean())
            cand_clusters.append(
                {
                    "box": (px1, py1, px2, py2),
                    "cl_mask": cl_mask,
                    "fish_count": fish_in_cl,
                    "wall_ratio": wall_px / float(max(h * w, 1)),
                    "bubble_density": bubble_density,
                    "raw_crop": raw_rgb[py1:py2, px1:px2],
                    "norm_crop": norm_rgb[py1:py2, px1:px2],
                }
            )

        if not cand_clusters:
            return np.zeros((h, w), dtype=np.float32), 0

        cand_clusters.sort(key=lambda c: c["fish_count"] * 100 + c["wall_ratio"] * 1000, reverse=True)
        cand_clusters = cand_clusters[:6]

        # Batch verify candidate school clusters with MobileNetV3-Large
        clf_results = self._classify_marine_batch([(c["raw_crop"], c["norm_crop"]) for c in cand_clusters])

        school_mask = np.zeros((h, w), dtype=np.float32)
        schools_confirmed = 0
        for cl, (m_prob, _) in zip(cand_clusters, clf_results):
            # Reject dense air-bubble curtains UNLESS MobileNetV3 strongly confirms a real fish school (m_prob >= 0.25)
            if cl["bubble_density"] > 0.035 and m_prob < 0.25:
                continue
            # Confirm if:
            #  (a) MobileNetV3 confirms marine life (m_prob >= 0.08) with >= 4 fish blobs, OR
            #  (b) >= 6 non-silver dark/colorful fish silhouettes (e.g. reef fish schools where small crops get lower MobileNetV3 score)
            dark_or_color_cnt = int(
                cv2.connectedComponents(((valid_fish > 0) & (dark_fish | colorful_fish) & cl["cl_mask"]).astype(np.uint8))[0]
                - 1
            )
            has_fish_group = (cl["fish_count"] >= 4 and m_prob >= 0.08) or (dark_or_color_cnt >= 6)
            if has_fish_group:
                schools_confirmed += 1
                px1, py1, px2, py2 = cl["box"]
                local_cl = cl["cl_mask"][py1:py2, px1:px2]
                local_fish = (valid_fish[py1:py2, px1:px2] & local_cl).astype(np.float32)
                # Edge-aligned individual fish silhouettes (soft, no harsh binary step!)
                ref_fish = guided_filter_color(img_f[py1:py2, px1:px2], local_fish, radius=4, eps=1.5e-3)
                ref_fish = np.clip((ref_fish - 0.10) / 0.72, 0.0, 1.0)
                if m_prob >= 0.12 and cl["fish_count"] >= 4:
                    local_wall = (wall_seed[py1:py2, px1:px2] & local_cl).astype(np.float32)
                    # Wide natural strobe-like Gaussian feather on dense fish-wall envelope so ZERO hard patch cutout ever appears!
                    sigma_f = max(14.0, min(h, w) * 0.022)
                    soft_wall = cv2.GaussianBlur(local_wall, (0, 0), sigmaX=sigma_f)
                    soft_wall = np.clip(soft_wall * 1.15, 0.0, 0.90)
                    local_out = np.maximum(ref_fish, soft_wall)
                else:
                    local_out = ref_fish
                school_mask[py1:py2, px1:px2] = np.maximum(school_mask[py1:py2, px1:px2], local_out)

        return school_mask, schools_confirmed

    def _detect_sardine_baitball(
        self,
        img_f: np.ndarray,
        depth_refined: np.ndarray,
        ui_mask: np.ndarray,
        bubble_density_map: np.ndarray,
        occupied: np.ndarray,
    ) -> np.ndarray:
        """
        Mode B: Sardine Baitball / Canopy Segmentation (沙丁鱼风暴宏观纹理团块检测):
        Sardine walls consist of 10,000+ tiny 2-8px silver-cyan needles that instance detectors miss
        and ADE20K mistakes for cliffs/rocks. Identified cleanly by:
          1. High fine-scale needle micro-texture (sigma=1.4 HF density > 0.022)
          2. High fine-to-medium frequency ratio (> 0.64, rejecting coarse rocks & round bubbles)
          3. Cool pelagic cyan-silver chromaticity (B >= G - 0.035 and R < G - 0.08, rejecting warm/green corals)
          4. Macro-scale contiguous mass (>= 6% image area)
        """
        h, w = img_f.shape[:2]
        lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        hf_fine = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=1.4))
        hf_med = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), sigmaX=4.0))
        fine_dens = cv2.GaussianBlur(hf_fine, (0, 0), sigmaX=8.0)
        med_dens = cv2.GaussianBlur(hf_med, (0, 0), sigmaX=8.0)
        freq_ratio = fine_dens / np.maximum(med_dens, 1e-4)

        cool_pelagic = (
            (img_f[:, :, 2] >= img_f[:, :, 1] - 0.035)
            & (img_f[:, :, 0] < img_f[:, :, 1] - 0.08)
            & (lum > 0.06)
        )
        # Exclude smooth sunlit open water (sunlit sardine glitter can reach high local brightness)
        sardine_seed = (
            (fine_dens > 0.018)
            & (freq_ratio > 0.63)
            & cool_pelagic
            & (bubble_density_map < 0.55)
            & (~ui_mask)
            & (occupied < 0.35)
        ).astype(np.uint8)

        close_k = max(21, int(round(min(h, w) * 0.036)) | 1)
        sardine_bin = cv2.morphologyEx(
            sardine_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        )
        sardine_bin = cv2.morphologyEx(
            sardine_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )

        n_c, cc, stats, _ = cv2.connectedComponentsWithStats(sardine_bin, connectivity=8)
        mass_mask = np.zeros((h, w), dtype=np.float32)
        min_area = int(0.06 * h * w)
        for ci in range(1, n_c):
            cx, cy, cbw, cbh, carea = stats[ci]
            if carea < min_area:
                continue
            comp = cc == ci
            # Verify strong fine-needle texture density inside the macro mass
            if float(fine_dens[comp].mean()) < 0.022 or float(freq_ratio[comp].mean()) < 0.65:
                continue
            # Fill interior dark/sunlit pockets inside the confirmed sardine baitball wall
            comp_u8 = comp.astype(np.uint8)
            contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(comp_u8, contours, -1, 1, thickness=-1)
            mass_mask[comp_u8 > 0] = 1.0

        if mass_mask.max() < 0.5:
            return mass_mask

        # Edge-aligned smooth boundary hugging the exact undulating baitball wall
        sardine_ref = guided_filter_color(img_f, mass_mask, radius=max(6, min(h, w) // 85), eps=1.5e-3)
        sardine_ref = cv2.GaussianBlur(np.clip((sardine_ref - 0.18) / 0.64, 0.0, 1.0), (0, 0), sigmaX=2.5)
        return np.clip(sardine_ref, 0.0, 1.0) * (1.0 - occupied) * (~ui_mask).astype(np.float32)

    def _segment_jackfish_school(
        self,
        img_f: np.ndarray,
        depth_refined: np.ndarray,
        water_dev: np.ndarray,
        ade_terrain: np.ndarray,
        seed_mask: np.ndarray,
        ui_mask: np.ndarray,
        occupied_diver: np.ndarray,
    ) -> np.ndarray:
        """
        Mode A: Jackfish / Metallic Pelagic School Full-Frame Expansion (杰克鱼风暴全图生长 + 3D 景深衰减):
        Expands from confirmed YOLOE/Pass-A fish seeds across tightly overlapping metallic silver fish
        with ZERO rectangular crop seams, strictly excluding warm/green coral reefs and smoothly fading
        distant background fish silhouettes into Background Water via 3D depth.
        """
        h, w = img_f.shape[:2]
        if seed_mask.max() < 0.25:
            return np.zeros((h, w), dtype=np.float32)

        lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        sw, sh = max(64, w // 2), max(64, h // 2)
        lum_s = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
        lm = cv2.GaussianBlur(lum_s, (0, 0), sigmaX=4.5)
        lstd = np.sqrt(np.maximum(cv2.GaussianBlur(lum_s * lum_s, (0, 0), sigmaX=4.5) - lm * lm, 0.0))
        lstd_full = cv2.resize(lstd, (w, h), interpolation=cv2.INTER_LINEAR)

        # Warm/greenish foreground coral reefs have R > B or G > B + 0.015 (or strong ADE20K coral terrain);
        # Silver Jackfish are cool/neutral metallic (B >= G - 0.025 and R <= B + 0.04)
        not_warm_coral = (
            (img_f[:, :, 2] >= img_f[:, :, 1] - 0.025)
            & (img_f[:, :, 0] <= img_f[:, :, 2] + 0.04)
            & (ade_terrain < 0.38)
        )
        # Reject smooth pure open water (low local texture AND low deviation from water)
        textured_fish = (lstd_full > 0.022) | (water_dev > 0.055)
        # 3D depth proximity: keep foreground & mid-ground fish, let far abyssal swirl stay in Background Water
        near_mid_depth = depth_refined > 0.16

        fish_cand = (
            not_warm_coral
            & textured_fish
            & near_mid_depth
            & (~ui_mask)
            & (occupied_diver < 0.35)
        ).astype(np.uint8)

        # Bridge narrow inter-fish gaps so dense overlapping jackfish form a unified school mass
        bridge_k = max(11, int(round(min(h, w) * 0.018)) | 1)
        fish_bridged = cv2.morphologyEx(
            fish_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k))
        )
        seed_bin = (seed_mask > 0.25) & not_warm_coral & (~ui_mask)
        union_bin = np.maximum(fish_bridged, seed_bin.astype(np.uint8))

        n_c, cc = cv2.connectedComponents(union_bin, connectivity=8)
        seed_labels = set(np.unique(cc[seed_bin])) - {0}
        if not seed_labels:
            return np.zeros((h, w), dtype=np.float32)

        grown = (np.isin(cc, list(seed_labels)) & (fish_cand > 0)).astype(np.float32)
        grown = np.maximum(grown, (seed_mask * not_warm_coral.astype(np.float32)))

        # Smooth 3D depth falloff so far-away silhouette fish melt organically into deep blue water
        depth_smooth = cv2.GaussianBlur(depth_refined, (0, 0), sigmaX=max(4.0, min(h, w) / 85.0))
        t_d = np.clip((depth_smooth - 0.14) / 0.28, 0.0, 1.0)
        depth_weight = t_d * t_d * (3.0 - 2.0 * t_d)

        grown = grown * depth_weight
        ref = guided_filter_color(img_f, grown, radius=4, eps=1.2e-3)
        ref = np.clip((ref - 0.12) / 0.68, 0.0, 1.0)
        return ref * (1.0 - occupied_diver) * (~ui_mask).astype(np.float32)

    def _decompose_diver_skin_vs_any_suit(
        self,
        raw_crop: np.ndarray,
        probs_18: np.ndarray,
        diver_crop_mask: np.ndarray,
        fin_ext_crop: np.ndarray,
        upright_angle: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Zero-Overlap, Seam-Snapped Bare Skin vs Any-Color Wetsuit/Swimsuit/Dive-Gear Partitioner!
          1. Rotates to upright anatomical coordinates (head at top, feet/fins at bottom).
          2. Locks hard dive gear (long fins, dive mask, hair/hood) strictly to Suit/Gear.
          3. Distinguishes Full-Body Wetsuits vs Partial Swimwear/Trunks (any color!).
          4. Snaps garment seams (waistband, hip-cut, ankle/wrist cuffs) to exact pixel edges
             and sharpens the partition so Skin and Suit NEVER overlap in muddy 50/50 zones!
        """
        ch, cw = raw_crop.shape[:2]
        r_up = rotate_img_90s(raw_crop, upright_angle).astype(np.float32) / 255.0
        diver_up = rotate_img_90s(diver_crop_mask, upright_angle)
        fin_ext_up = rotate_img_90s(fin_ext_crop, upright_angle)
        probs_up = np.stack([rotate_img_90s(probs_18[c], upright_angle) for c in range(18)], axis=0)

        uh, uw = diver_up.shape[:2]
        fg = diver_up > 0.35
        if np.count_nonzero(fg) < 20:
            z = np.zeros((ch, cw), dtype=np.float32)
            return z, diver_crop_mask.copy()

        ys, _ = np.where(fg)
        y_top, y_bot = int(ys.min()), int(ys.max())
        span_h = max(y_bot - y_top, 1)
        rel_y = np.clip((np.arange(uh, dtype=np.float32)[:, None] - y_top) / float(span_h), 0.0, 1.0)

        # SegFormer-B2 classes in upright space
        hair_hood_mask = probs_up[1] + probs_up[2] + probs_up[3]
        torso_cls = probs_up[4]
        pants_dress = probs_up[5] + probs_up[6] + probs_up[7] + probs_up[8]
        shoes_fins = probs_up[9] + probs_up[10]
        bag_scarf = probs_up[16] + probs_up[17]
        face_cls = probs_up[11]
        legs_cls = probs_up[12] + probs_up[13]
        arms_cls = probs_up[14] + probs_up[15]

        # 1. Hard Fins Lock: SegFormer shoes(9,10) + grown fin blades (orientation-independent so horizontal/curved divers keep full fins!)
        # Protect bare calves/shins/arms where legs_cls or arms_cls is strong and shoes_fins is weak!
        bare_limb_guard = (((legs_cls + arms_cls) > 0.28) & (shoes_fins < 0.28)).astype(np.float32)
        fin_union = np.clip(shoes_fins * 1.15 + fin_ext_up * 1.35 * (1.0 - bare_limb_guard), 0.0, 1.0) * (1.0 - bare_limb_guard * 0.90)
        has_long_fins = float(((fin_union > 0.30) & fg).sum()) / float(max(fg.sum(), 1)) > 0.10
        if has_long_fins:
            # Lock distal blade zone only where NOT clearly bare shin skin
            fin_union = np.maximum(fin_union, (rel_y > 0.78).astype(np.float32) * (1.0 - bare_limb_guard) * 0.95)
        fin_closed = cv2.morphologyEx(
            (fin_union > 0.32).astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        ).astype(np.float32)
        fin_union = np.maximum(fin_union, fin_closed * (1.0 - bare_limb_guard) * 0.95)
        hard_gear = np.clip(fin_union + bag_scarf, 0.0, 1.0)

        # 2. Water-column-normalized 3-channel RGB reflectance (cancels vertical depth darkening while preserving full skin vs suit contrast!)
        lum = 0.18 * r_up[:, :, 0] + 0.54 * r_up[:, :, 1] + 0.28 * r_up[:, :, 2]
        bg_w = np.clip(1.0 - diver_up, 0.04, 1.0)
        local_water_lum = cv2.GaussianBlur(lum * bg_w, (0, 0), sigmaX=max(18.0, uw * 0.18)) / (
            cv2.GaussianBlur(bg_w, (0, 0), sigmaX=max(18.0, uw * 0.18)) + 1e-4
        )
        feat = np.clip(r_up / np.maximum(local_water_lum[:, :, None], 0.08), 0.0, 2.6)  # [uh, uw, 3]

        # 3. Detect Full-Body Wetsuit vs Partial Swimwear/Trunks
        # Measure bare limbs over the diver's BODY only (excluding giant long fins so fins don't dilute bare_limbs_mean!)
        body_only = fg & (hard_gear < 0.30)
        body_ref = body_only if np.count_nonzero(body_only) >= 20 else fg
        bare_limbs_mean = float((arms_cls + legs_cls)[body_ref].mean())
        torso_zone = (torso_cls > 0.42) & body_ref
        suit_core = (pants_dress > 0.48) & body_ref

        is_full_wetsuit = bare_limbs_mean < 0.055
        if (not is_full_wetsuit) and float(legs_cls[body_ref].mean()) < 0.032 and np.count_nonzero(torso_zone) >= 15 and np.count_nonzero(suit_core) >= 15:
            norm_c = r_up / np.maximum(r_up.sum(axis=-1, keepdims=True), 0.06)
            t_c = np.median(norm_c[torso_zone], axis=0)
            s_c = np.median(norm_c[suit_core], axis=0)
            if float(np.linalg.norm(t_c - s_c)) < 0.058:
                is_full_wetsuit = True

        if is_full_wetsuit:
            # Full-body wetsuit (any color: silver, black, white, colored):
            # ONLY bare distal hands (rel_y > 0.28 outside torso/legs) and exposed chin (rel_y < 0.14) are skin!
            # Exposed face must be warmer (higher R share) than the suit material itself; a shiny wetsuit chest never qualifies
            r_share = r_up[:, :, 0] / np.maximum(r_up.sum(axis=-1), 0.06)
            suit_r_share = float(np.median(r_share[fg & (torso_cls + pants_dress > 0.4)])) if np.any(fg & (torso_cls + pants_dress > 0.4)) else 0.2
            exposed_face = (
                (rel_y < 0.12)
                & (face_cls > 0.55)
                & (face_cls > torso_cls * 2.0)
                & (hair_hood_mask < 0.30)
                & (torso_cls < 0.10)
                & (r_share > suit_r_share * 1.15)
            ).astype(np.float32)
            exposed_hands = (
                (rel_y > 0.28)
                & (arms_cls > 0.45)
                & (torso_cls < 0.12)
                & (pants_dress < 0.12)
                & (hard_gear < 0.20)
            ).astype(np.float32)
            skin_raw = np.clip(exposed_face + exposed_hands, 0.0, 1.0)
        else:
            # Partial swimwear / bikini / trunks / shirtless:
            limb_skin_seed = ((arms_cls + legs_cls) > 0.35) & (pants_dress < 0.28) & (hard_gear < 0.25) & fg
            if np.count_nonzero(limb_skin_seed) < 12:
                limb_skin_seed = ((face_cls + arms_cls + legs_cls) > 0.25) & (pants_dress < 0.35) & fg

            suit_eroded = cv2.erode(
                suit_core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            ).astype(bool)
            if np.count_nonzero(suit_eroded) < 10:
                suit_eroded = suit_core

            if np.count_nonzero(limb_skin_seed) >= 8 and np.count_nonzero(suit_eroded) >= 8:
                seed_feats = feat[limb_skin_seed]
                seed_lums = seed_feats[:, 1]
                target_l = np.percentile(seed_lums, 32)
                band = np.abs(seed_lums - target_l) <= max(0.10, float(np.std(seed_lums)) * 0.65)
                skin_proto = np.median(seed_feats[band] if np.any(band) else seed_feats, axis=0)
                suit_proto = np.median(feat[suit_eroded], axis=0)
                proto_sep = float(np.linalg.norm(skin_proto - suit_proto))
            else:
                skin_proto = None
                suit_proto = None
                proto_sep = 0.0

            torso_is_bare = False
            if skin_proto is not None and np.count_nonzero(torso_zone) >= 10 and proto_sep > 0.10:
                torso_med = np.median(feat[torso_zone], axis=0)
                d_ts = float(np.linalg.norm(torso_med - skin_proto))
                d_tp = float(np.linalg.norm(torso_med - suit_proto))
                if d_ts < d_tp * 0.95:
                    torso_is_bare = True

            seg_skin_prior = (
                arms_cls
                + legs_cls * (1.0 - 0.35 * pants_dress)
                + (torso_cls if torso_is_bare else np.zeros_like(torso_cls))
                + face_cls * (1.0 - 0.85 * hair_hood_mask)
            )
            seg_suit_prior = (
                (np.zeros_like(hair_hood_mask) if torso_is_bare else hair_hood_mask)
                + pants_dress * 0.72
                + (np.zeros_like(torso_cls) if torso_is_bare else torso_cls)
                + hard_gear
            )
            spatial_prior = np.clip(0.5 + 0.42 * (seg_skin_prior - seg_suit_prior), 0.0, 1.0)

            if skin_proto is not None and proto_sep > 0.10:
                d_skin = np.linalg.norm(feat - skin_proto[None, None, :], axis=-1)
                d_suit = np.linalg.norm(feat - suit_proto[None, None, :], axis=-1)
                temp = max(proto_sep * 0.28, 0.06)
                appear_skin = 1.0 / (1.0 + np.exp(-(d_suit - d_skin) / temp))
                skin_raw = 0.78 * appear_skin + 0.22 * spatial_prior
            else:
                skin_raw = spatial_prior

            # Lock dark swimwear / black bikini / black trunks ONLY when torso is NOT bare (e.g. wearing bikini/swimsuit)
            # OR inside the lower pants/shorts zone — NEVER carve shadowed armpit/rib creases out of a shirtless diver!
            if skin_proto is not None:
                skin_g_ref = float(skin_proto[1])
            else:
                body_fg = fg & (hard_gear < 0.30)
                skin_g_ref = float(np.percentile(feat[:, :, 1][body_fg], 68)) if np.any(body_fg) else 0.75
            # Anchor head zone semantically from SegFormer face(11) + hair(2) + sunglasses(3)
            # (never hardcode rel_y < 0.23, which misses the head whenever a diver raises an arm overhead!)
            sem_head = ((probs_up[2] + probs_up[3] + probs_up[11]) > 0.22).astype(np.uint8)
            if np.any(sem_head):
                head_zone = cv2.dilate(
                    sem_head, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                ).astype(np.float32)
            else:
                head_zone = (rel_y < 0.23).astype(np.float32)

            if not torso_is_bare:
                dark_bikini_raw = (fg & (hard_gear < 0.30) & (feat[:, :, 1] < skin_g_ref * 0.54)).astype(np.uint8)
                dark_bikini = cv2.morphologyEx(
                    dark_bikini_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                ).astype(np.float32)
                skin_raw = skin_raw * (1.0 - 0.92 * dark_bikini)
                # For clothed divers, only keep strong hair/sunglasses out of bare face skin
                head_lock = (probs_up[2] + probs_up[3]) * 0.85
                skin_raw = skin_raw * (1.0 - head_lock)
            else:
                # For shirtless divers: keep the ENTIRE bare upper body (head, face, chin, neck, chest, shoulders, armpits)
                # continuous in skinMask so there is ZERO half-brown/half-black hair split, ZERO black-chin artifact,
                # and ZERO white neck seam! Dark hair & black dive masks naturally stay pure neutral-black in the shader.
                bare_upper_zone = (
                    fg & (rel_y <= 0.48) & (pants_dress < 0.38) & (hard_gear < 0.35)
                )
                skin_raw = np.where(bare_upper_zone, np.maximum(skin_raw, 0.90), skin_raw)
                dark_trunks_raw = (
                    fg & (hard_gear < 0.30) & (rel_y > 0.46) & (pants_dress > 0.25) & (feat[:, :, 1] < skin_g_ref * 0.56)
                ).astype(np.uint8)
                skin_raw = skin_raw * (1.0 - 0.90 * dark_trunks_raw.astype(np.float32))
                head_lock = np.zeros_like(skin_raw)

            # Bare feet recovery when diver is NOT wearing long fins (e.g. barefoot freediver at rel_y > 0.86)
            if (not has_long_fins) and skin_proto is not None and suit_proto is not None:
                foot_zone = (rel_y > 0.86) & fg
                bare_foot_match = foot_zone & (d_skin < d_suit * 0.88)
                skin_raw = np.where(bare_foot_match, np.maximum(skin_raw, 0.82), skin_raw)

            skin_raw = skin_raw * (1.0 - np.clip(hard_gear * 1.5, 0.0, 1.0))

        # 4. Edge-Preserving Guided Filter + Morphological Pinhole Closure (NO outer-fringe suit halo!)
        skin_guided = guided_filter_color(r_up, skin_raw.astype(np.float32), radius=2, eps=4e-4)
        # Fill tiny shadow pinholes (e.g. armpit creases) inside continuous bare skin regions,
        # but NEVER re-fill dark hair or dive mask inside the head zone!
        skin_bin_closed = cv2.morphologyEx(
            (skin_guided > 0.48).astype(np.uint8),
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(np.float32)
        head_protect = head_lock if "head_lock" in locals() else np.zeros_like(skin_guided)
        skin_guided = np.maximum(skin_guided, skin_bin_closed * 0.62 * (1.0 - hard_gear) * (1.0 - head_protect))

        # Smooth anti-aliased partition between Skin and Suit (avoids harsh 1px jagged stair-stepping)
        skin_sharp_up = np.clip((skin_guided - 0.50) / 0.24 + 0.50, 0.0, 1.0)

        skin_sharp = unrotate_img_90s(skin_sharp_up, upright_angle)
        if skin_sharp.shape != (ch, cw):
            skin_sharp = cv2.resize(skin_sharp, (cw, ch), interpolation=cv2.INTER_LINEAR)

        skin_crop = diver_crop_mask * skin_sharp
        suit_crop = diver_crop_mask * (1.0 - skin_sharp)
        return skin_crop, suit_crop

    def analyze(self, raw_rgb: np.ndarray) -> Dict[str, Any]:
        self.ensure_loaded()
        t0 = time.time()

        h, w = raw_rgb.shape[:2]
        img_f = raw_rgb.astype(np.float32) / 255.0
        ui_mask = self._detect_ui_letterbox_mask(img_f)
        norm_rgb = underwater_pre_normalize(raw_rgb)
        norm_pil = Image.fromarray(norm_rgb)

        # 1. 3D Proximity / Depth Map + ADE20K Scene + Global Multi-Angle Foreground
        depth_raw = self._predict_depth(norm_pil, (h, w))
        depth_refined = guided_filter_color(img_f, depth_raw, radius=max(6, min(h, w) // 80), eps=1.5e-3)

        ade_water, ade_ripple_noise, ade_terrain, ade_person, ade_animal = self._predict_ade_groups(norm_pil, (h, w))
        global_human_fg = self._predict_global_human_fg(norm_rgb)

        # Suppress any UI letterbox bars immediately across all semantic maps
        if np.any(ui_mask):
            valid_f = (~ui_mask).astype(np.float32)
            ade_terrain = ade_terrain * valid_f
            ade_person = ade_person * valid_f
            ade_animal = ade_animal * valid_f
            global_human_fg = global_human_fg * valid_f

        # Gate ade_terrain with local structural texture so smooth deep-blue open ocean water
        # (which ADE20K can hallucinate as 'mountain/rock' in wide pelagic shots!) never becomes reef!
        img_lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        gray_s = cv2.resize(img_lum, (max(64, w // 2), max(64, h // 2)), interpolation=cv2.INTER_AREA)
        l_mean = cv2.GaussianBlur(gray_s, (0, 0), sigmaX=4.0)
        l_std = np.sqrt(np.maximum(cv2.GaussianBlur(gray_s * gray_s, (0, 0), sigmaX=4.0) - l_mean * l_mean, 0.0))
        tex_gate = cv2.resize(
            cv2.GaussianBlur(np.clip((l_std - 0.010) / 0.018, 0.0, 1.0), (0, 0), sigmaX=12.0),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        ade_terrain = ade_terrain * np.clip(tex_gate * 1.8, 0.0, 1.0)

        # Pure open-water seed for background water modeling (exclude UI letterbox AND high-texture fish walls!)
        smooth_water = cv2.resize(l_std, (w, h), interpolation=cv2.INTER_LINEAR) < 0.022
        water_seed = (~ui_mask) & smooth_water & (ade_water > 0.55) & (global_human_fg < 0.15)
        if float(water_seed.mean()) < 0.12:
            water_seed = (~ui_mask) & smooth_water & (global_human_fg < 0.20)
        if float(water_seed.mean()) < 0.08:
            water_seed = (~ui_mask) & (depth_refined < float(np.percentile(depth_refined[~ui_mask], 48))) & (global_human_fg < 0.20)
        water_dev, bg_water = self._compute_water_deviation(img_f, water_seed)

        # 2. Isolate Non-Terrain Foreground Entities (Multiple Divers & Multiple Marine Animals!)
        img_lum = 0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2]
        bg_lum = 0.18 * bg_water[:, :, 0] + 0.54 * bg_water[:, :, 1] + 0.28 * bg_water[:, :, 2]
        is_bubble_glare = (img_lum - bg_lum > 0.14) & (img_f[:, :, 2] >= img_f[:, :, 0] - 0.02)
        # Smooth bubble density field to suppress speckled bubble curtains from spawning false marine blobs
        bubble_density_map = cv2.GaussianBlur(is_bubble_glare.astype(np.float32), (0, 0), sigmaX=max(12.0, min(h, w) * 0.025))

        # 1.5 Open-Vocabulary Pixel-Accurate Instance Segmentation (YOLOE-11s-seg-pf, ~110ms)
        yoloe_marine_raw, yoloe_person_mask, yoloe_marine_count, yoloe_species = self._predict_yoloe_instances(
            raw_rgb, ade_terrain, ui_mask
        )
        yoloe_has_school = (yoloe_marine_count >= 5) and (float(yoloe_marine_raw.mean()) > 0.04)

        # 2. Pass A: Semantic Foreground Entities (Multiple Divers & Detected Marine Animals)
        # Keep global_human_fg UN-SUPPRESSED so divers swimming inside fish schools are always evaluated by SegFormer-B2!
        sem_entity_seed = np.maximum(
            np.clip(ade_person + ade_animal + yoloe_person_mask, 0.0, 1.0),
            global_human_fg * np.clip(1.0 - ade_terrain * 1.3, 0.0, 1.0),
        )
        entity_seed = sem_entity_seed
        entity_bin = (entity_seed > 0.30).astype(np.uint8)
        # Moderate close kernel: bridges ankle-to-fin gaps without merging two separate nearby divers!
        close_k = max(5, int(round(min(h, w) * 0.009)) | 1)
        entity_bin = cv2.morphologyEx(
            entity_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        )

        num_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(entity_bin, connectivity=8)
        min_entity_area = max(80, int(0.0010 * h * w))

        # Collect candidate entities (sorted largest-first, cap at 12 for bounded latency even in crowded scenes)
        candidates: List[Dict[str, Any]] = []
        for idx in range(1, num_cc):
            x, y, bw, bh, area = stats[idx]
            if area < min_entity_area:
                continue
            if self._is_corner_ui_badge(x, y, bw, bh, w, h):
                continue
            comp_mask = cc_map == idx
            # Defer terrain filtering until AFTER MobileNetV3 classifies marine_prob so textured whales aren't dropped as rock!

            pad_x = max(16, int(round(0.32 * bw)))
            pad_y = max(16, int(round(0.32 * bh)))
            cx1, cy1 = max(0, x - pad_x), max(0, y - pad_y)
            cx2, cy2 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
            candidates.append(
                {
                    "idx": idx,
                    "box": (x, y, bw, bh),
                    "crop_box": (cx1, cy1, cx2, cy2),
                    "area": area,
                    "comp_mask": comp_mask,
                    "raw_crop": raw_rgb[cy1:cy2, cx1:cx2],
                    "norm_crop": norm_rgb[cy1:cy2, cx1:cx2],
                }
            )

        candidates.sort(key=lambda c: c["area"], reverse=True)
        candidates = candidates[:12]

        # Single batched MobileNetV3-Large call across ALL candidates!
        marine_batch_res = self._classify_marine_batch([(c["raw_crop"], c["norm_crop"]) for c in candidates])

        total_skin = np.zeros((h, w), dtype=np.float32)
        total_suit = np.zeros((h, w), dtype=np.float32)
        total_diver = np.zeros((h, w), dtype=np.float32)
        total_marine = np.zeros((h, w), dtype=np.float32)
        school_seed_from_pass_a = np.zeros((h, w), dtype=np.float32)

        diver_count = 0
        marine_species_found: List[str] = []

        for cand, (marine_prob, species_cn) in zip(candidates, marine_batch_res):
            x, y, bw, bh = cand["box"]
            cx1, cy1, cx2, cy2 = cand["crop_box"]
            area = cand["area"]
            comp_mask = cand["comp_mask"]
            raw_crop = cand["raw_crop"]
            norm_crop = cand["norm_crop"]

            # Skip real rock cliffs/coral reefs unless MobileNetV3 confirms a marine animal or ADE sees a diver!
            terr_m = float(ade_terrain[comp_mask].mean())
            if terr_m > 0.38 and float(ade_person[comp_mask].mean()) < 0.20 and float(yoloe_person_mask[comp_mask].mean()) < 0.20 and marine_prob < 0.25:
                continue

            # Skip tiny disconnected tail/fin fragment already absorbed into an adjacent large marine animal
            if float((total_marine[comp_mask] > 0.35).mean()) > 0.30:
                continue

            # Fast-path clear marine animals & confirmed YOLOE fish without running heavy SegFormer-B2!
            ade_p_mean = float(ade_person[comp_mask].mean())
            g_fg_mean = float(global_human_fg[comp_mask].mean())
            yoloe_m_mean = float(yoloe_marine_raw[comp_mask].mean())
            yoloe_p_mean = float(yoloe_person_mask[comp_mask].mean())
            is_saliency_only = float(sem_entity_seed[comp_mask].mean()) < 0.22
            if is_saliency_only:
                if marine_prob < 0.18:
                    continue
                anat = {}
                is_human_diver = False
            elif marine_prob >= 0.55 and yoloe_p_mean < 0.35:
                # High-confidence ImageNet marine animal (e.g. blue shark 0.79, blue whale 0.78, turtle 0.75):
                # ADE20K has no shark/whale class and dumps pelagic silhouettes into 'person', so trust MobileNetV3!
                anat = {}
                is_human_diver = False
            elif marine_prob >= 0.35 and ade_p_mean < 0.12 and yoloe_p_mean < 0.15:
                anat = {}
                is_human_diver = False
            elif marine_prob >= 0.30 and ade_p_mean < 0.08 and g_fg_mean < 0.30:
                anat = {}
                is_human_diver = False
            else:
                cand_angles = [0, 180] if bh >= 0.85 * bw else [90, 270, 0, 180]
                anat = self._evaluate_crop_anatomy(raw_crop, norm_crop, cand_angles, marine_prob=marine_prob)
                anatomy_sum = float(anat.get("anatomy_sum", 0.0))
                face_m = float(anat.get("face_mean", 0.0))
                limbs_shoes_m = float(anat.get("arms_mean", 0.0) + anat.get("legs_mean", 0.0) + anat.get("shoes_mean", 0.0))
                min_limbs = 0.080 if marine_prob >= 0.35 else 0.045
                if yoloe_m_mean > 0.62 and yoloe_p_mean < 0.10 and ade_p_mean < 0.05:
                    # Candidate is heavily inside a YOLOE fish mask -> require strong human anatomy so jackfish never get orange skin!
                    is_human_diver = (anatomy_sum >= 0.22) and (limbs_shoes_m >= 0.14)
                elif yoloe_p_mean < 0.05 and ade_p_mean < 0.06 and (marine_prob >= 0.12 or yoloe_has_school):
                    # Dense fish-school / dark rock shadow with zero YOLOE & ADE person signal -> prevent phantom diver!
                    is_human_diver = (anatomy_sum >= 0.24) and (limbs_shoes_m >= 0.14)
                elif area < int(0.004 * h * w) and marine_prob >= 0.20 and yoloe_p_mean < 0.15:
                    # Tiny fin-tip fragment on a fish/marine close-up should not spawn a fake diver
                    is_human_diver = (anatomy_sum >= 0.24) and (limbs_shoes_m >= 0.14)
                else:
                    is_human_diver = (anatomy_sum >= 0.085) and (limbs_shoes_m >= min_limbs)

            if is_human_diver:
                diver_count += 1
                probs_18 = anat["probs"]
                seg_crop_fg = 1.0 - probs_18[0]

                dev_crop = water_dev[cy1:cy2, cx1:cx2]
                crop_lum = img_lum[cy1:cy2, cx1:cx2]
                crop_bg_lum = bg_lum[cy1:cy2, cx1:cx2]
                fin_seed = ((probs_18[9] + probs_18[10] + probs_18[6] + probs_18[12] + probs_18[13]) > 0.25).astype(np.uint8)
                fin_dil = cv2.dilate(
                    fin_seed,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(25, bw // 2), max(25, bh // 2))),
                )
                # Grow connected black OR bright white/silver/blue long freediving fin blades (avoid swallowing dense fish schools!)
                fish_block = (yoloe_marine_raw[cy1:cy2, cx1:cx2] < 0.35) if yoloe_has_school else True
                high_contrast_gear = (
                    ((dev_crop > max(0.095, float(np.percentile(dev_crop, 75)))) | (crop_lum - crop_bg_lum > 0.10))
                    & (fin_dil > 0)
                    & (ade_terrain[cy1:cy2, cx1:cx2] < 0.35)
                    & fish_block
                    & (~ui_mask[cy1:cy2, cx1:cx2])
                )
                # Bridge ONLY thin raised arm/wrist gaps (classes 14, 15) without filling armpit or inner-thigh water gaps!
                arm_prob = probs_18[14] + probs_18[15]
                limb_bridge = cv2.morphologyEx(
                    (arm_prob > 0.16).astype(np.uint8),
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                )
                union_fg_bin = ((seg_crop_fg > 0.32) | (limb_bridge > 0) | high_contrast_gear).astype(np.uint8)
                n_u, u_cc = cv2.connectedComponents(union_fg_bin)
                core_labels = set(np.unique(u_cc[seg_crop_fg > 0.50])) - {0}
                connected_fg = np.isin(u_cc, list(core_labels)).astype(np.float32)

                fin_ext_crop = np.clip(connected_fg - seg_crop_fg, 0.0, 1.0)
                raw_diver_crop = np.maximum(seg_crop_fg * connected_fg, connected_fg * 0.92)

                crop_f = raw_crop.astype(np.float32) / 255.0
                refined_diver_crop = guided_filter_color(crop_f, raw_diver_crop, radius=3, eps=6e-4)
                refined_diver_crop = np.clip((refined_diver_crop - 0.28) / 0.52, 0.0, 1.0)

                s_crop, w_crop = self._decompose_diver_skin_vs_any_suit(
                    raw_crop, probs_18, refined_diver_crop, fin_ext_crop, upright_angle=int(anat.get("angle", 0))
                )
                # Reject phantom dark-blob divers with zero skin, tiny area, and zero YOLOE/ADE person confirmation
                if (
                    float(s_crop.sum()) < 15.0
                    and float(w_crop.sum()) < 0.008 * h * w
                    and yoloe_p_mean < 0.05
                    and ade_p_mean < 0.06
                ):
                    diver_count = max(0, diver_count - 1)
                    continue

                total_skin[cy1:cy2, cx1:cx2] = np.maximum(total_skin[cy1:cy2, cx1:cx2], s_crop)
                total_suit[cy1:cy2, cx1:cx2] = np.maximum(total_suit[cy1:cy2, cx1:cx2], w_crop)
                total_diver[cy1:cy2, cx1:cx2] = np.maximum(total_diver[cy1:cy2, cx1:cx2], refined_diver_crop)

            elif (marine_prob >= 0.10 or float(ade_animal[comp_mask].mean()) >= 0.03) and (terr_m < 0.28 or marine_prob >= 0.38):
                probs_18 = anat.get("probs")
                seg_silhouette = (1.0 - probs_18[0]) if probs_18 is not None else entity_seed[cy1:cy2, cx1:cx2]

                dev_crop = water_dev[cy1:cy2, cx1:cx2]
                depth_crop = depth_refined[cy1:cy2, cx1:cx2]
                dev_norm = np.clip((dev_crop - 0.035) / 0.095, 0.0, 1.0)
                depth_obj = np.clip((depth_crop - np.percentile(depth_crop, 25)) / 0.35, 0.0, 1.0)

                # Only allow depth/dev expansion when NOT on coral reef terrain (eliminates rectangular coral crop boxes!)
                if terr_m < 0.15:
                    marine_crop_raw = np.maximum(
                        seg_silhouette,
                        np.clip(0.65 * dev_norm + 0.45 * depth_obj, 0.0, 1.0) * (dev_norm > 0.18).astype(np.float32),
                    )
                else:
                    marine_crop_raw = seg_silhouette
                m_bin = (marine_crop_raw > 0.30).astype(np.uint8)
                m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                n_m, m_cc = cv2.connectedComponents(m_bin)
                core_in_crop = comp_mask[cy1:cy2, cx1:cx2]
                m_labels = set(np.unique(m_cc[core_in_crop])) - {0}
                marine_connected = np.isin(m_cc, list(m_labels)).astype(np.float32)

                # Guard against rectangular crop-box artifacts inside massive fish schools:
                # if marine_connected fills > 58% of an interior crop, feed it as a school seed rather than a hard box!
                ch_m, cw_m = marine_connected.shape[:2]
                touches_interior = int(cx1 > 0 and marine_connected[:, 0].mean() > 0.25) + int(
                    cx2 < w and marine_connected[:, -1].mean() > 0.25
                ) + int(cy1 > 0 and marine_connected[0, :].mean() > 0.25) + int(
                    cy2 < h and marine_connected[-1, :].mean() > 0.25
                )
                if touches_interior >= 2 and float(marine_connected.mean()) > 0.50:
                    school_seed_from_pass_a[cy1:cy2, cx1:cx2] = np.maximum(
                        school_seed_from_pass_a[cy1:cy2, cx1:cx2],
                        seg_silhouette * (marine_prob >= 0.40),
                    )
                    if "鱼群" not in marine_species_found:
                        marine_species_found.append("鱼群")
                    continue

                marine_soft = np.maximum(seg_silhouette * marine_connected, marine_crop_raw * marine_connected)
                crop_f = raw_crop.astype(np.float32) / 255.0
                marine_refined_crop = guided_filter_color(crop_f, marine_soft, radius=5, eps=8e-4)
                marine_refined_crop = np.clip((marine_refined_crop - 0.24) / 0.52, 0.0, 1.0)
                # Feather interior crop borders smoothly so a partial crop never leaves a hard rectangular seam
                ch_m, cw_m = marine_refined_crop.shape[:2]
                b_fade = max(4, min(14, min(ch_m, cw_m) // 10))
                if cx1 > 0:
                    marine_refined_crop[:, :b_fade] *= np.linspace(0.0, 1.0, b_fade, dtype=np.float32)[None, :]
                if cx2 < w:
                    marine_refined_crop[:, -b_fade:] *= np.linspace(1.0, 0.0, b_fade, dtype=np.float32)[None, :]
                if cy1 > 0:
                    marine_refined_crop[:b_fade, :] *= np.linspace(0.0, 1.0, b_fade, dtype=np.float32)[:, None]
                if cy2 < h:
                    marine_refined_crop[-b_fade:, :] *= np.linspace(1.0, 0.0, b_fade, dtype=np.float32)[:, None]

                # Only count as a new distinct marine animal if it's not a tiny fragment of an existing one
                existing_overlap = float((total_marine[cy1:cy2, cx1:cx2] * marine_refined_crop).sum()) / float(
                    max(marine_refined_crop.sum(), 1.0)
                )
                if existing_overlap < 0.25 and area >= int(0.0020 * h * w):
                    marine_species_found.append(species_cn)

                total_marine[cy1:cy2, cx1:cx2] = np.maximum(total_marine[cy1:cy2, cx1:cx2], marine_refined_crop)

        # 2.35 Merge YOLOE Pixel-Accurate Marine Masks (true per-fish contours — zero rectangular blocks, zero inverted water!)
        if yoloe_marine_count > 0:
            yoloe_marine_ref = guided_filter_color(img_f, yoloe_marine_raw, radius=3, eps=8e-4)
            yoloe_marine_ref = np.clip((yoloe_marine_ref - 0.15) / 0.65, 0.0, 1.0)
            total_marine = np.maximum(total_marine, yoloe_marine_ref * (1.0 - total_diver))
            if yoloe_has_school and "鱼群" not in marine_species_found:
                marine_species_found.append("鱼群")
            else:
                for sp in yoloe_species:
                    if sp not in marine_species_found:
                        marine_species_found.append(sp)

        # 2.4 Pass B: Saliency-Based Pelagic Marine Recovery (ONLY when YOLOE didn't already segment a fish school!)
        if not yoloe_has_school:
            occupied_a = np.clip(total_diver + total_marine, 0.0, 1.0)
            diver_halo = cv2.dilate(
                (total_diver > 0.30).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            ).astype(np.float32)
            ys_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            # Smooth vertical attenuation near sunlit surface (never a hard horizontal binary cliff across bright sand!)
            surface_glare_soft = (
                np.clip((0.30 - ys_norm) / 0.16, 0.0, 1.0)
                * np.clip((img_lum - 0.58) / 0.14, 0.0, 1.0)
                * (img_f[:, :, 2] >= img_f[:, :, 0] - 0.04).astype(np.float32)
            )
            depth_sal = np.clip((depth_refined - float(np.percentile(depth_refined[~ui_mask], 55))) / 0.28, 0.0, 1.0)
            dev_sal = np.clip((water_dev - 0.060) / 0.085, 0.0, 1.0)
            sal_map = (
                depth_sal
                * dev_sal
                * (bubble_density_map < 0.025).astype(np.float32)
                * (ade_ripple_noise < 0.25).astype(np.float32)
                * (1.0 - surface_glare_soft)
                * (occupied_a < 0.25).astype(np.float32)
                * (diver_halo < 0.5).astype(np.float32)
                * (~ui_mask).astype(np.float32)
            )
            # Only segment depth+deviation salient foreground entities (never union flat seabed/sand/blurry coral sheets!)
            sal_union = sal_map > 0.22
            sal_bin = cv2.morphologyEx(
                sal_union.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            )
            n_s, s_cc, s_stats, _ = cv2.connectedComponentsWithStats(sal_bin, connectivity=8)
            sal_cands: List[Dict[str, Any]] = []
            for si in range(1, n_s):
                sx, sy, sbw, sbh, sarea = s_stats[si]
                if sarea < max(200, int(0.004 * h * w)) or sarea > int(0.50 * h * w):
                    continue
                if self._is_corner_ui_badge(sx, sy, sbw, sbh, w, h):
                    continue
                s_mask = s_cc == si
                px1, py1 = max(0, sx - int(0.20 * sbw)), max(0, sy - int(0.20 * sbh))
                px2, py2 = min(w, sx + sbw + int(0.20 * sbw)), min(h, sy + sbh + int(0.20 * sbh))
                sal_cands.append(
                    {
                        "crop_box": (px1, py1, px2, py2),
                        "mask": s_mask,
                        "terr_mean": float(ade_terrain[s_mask].mean()),
                        "raw_crop": raw_rgb[py1:py2, px1:px2],
                        "norm_crop": norm_rgb[py1:py2, px1:px2],
                    }
                )
            # Also inspect compact, isolated ade_terrain islands (e.g. whales/sharks mislabeled as rock by ADE20K)
            # while strictly excluding wide seabed/coral walls (area > 28% or spanning image width/height)!
            terr_isl = ((ade_terrain > 0.35) & (occupied_a < 0.25) & (~ui_mask) & (surface_glare_soft < 0.45)).astype(np.uint8)
            terr_isl = cv2.morphologyEx(terr_isl, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            n_ti, ti_cc, ti_stats, _ = cv2.connectedComponentsWithStats(terr_isl, connectivity=8)
            for ti in range(1, n_ti):
                tx, ty, tbw, tbh, tarea = ti_stats[ti]
                if tarea < max(300, int(0.006 * h * w)) or tarea > int(0.28 * h * w):
                    continue
                if tbw > int(0.85 * w) or tbh > int(0.88 * h):
                    continue
                if self._is_corner_ui_badge(tx, ty, tbw, tbh, w, h):
                    continue
                t_mask = ti_cc == ti
                px1, py1 = max(0, tx - int(0.18 * tbw)), max(0, ty - int(0.18 * tbh))
                px2, py2 = min(w, tx + tbw + int(0.18 * tbw)), min(h, ty + tbh + int(0.18 * tbh))
                sal_cands.append(
                    {
                        "crop_box": (px1, py1, px2, py2),
                        "mask": t_mask,
                        "terr_mean": 0.65,  # Require higher MobileNetV3 confidence (>= 0.45) to rescue from terrain
                        "raw_crop": raw_rgb[py1:py2, px1:px2],
                        "norm_crop": norm_rgb[py1:py2, px1:px2],
                    }
                )
            if sal_cands:
                sal_cands = sal_cands[:6]
                sal_res = self._classify_marine_batch([(c["raw_crop"], c["norm_crop"]) for c in sal_cands])
                for sc, (m_prob, sp_cn) in zip(sal_cands, sal_res):
                    min_m_prob = 0.45 if sc["terr_mean"] > 0.40 else 0.28
                    if m_prob >= min_m_prob:
                        px1, py1, px2, py2 = sc["crop_box"]
                        # Refine ONLY the exact connected component mask (never dilate to fill the rectangular crop box!)
                        local_m = sc["mask"][py1:py2, px1:px2].astype(np.float32)
                        ref_m = guided_filter_color(img_f[py1:py2, px1:px2], local_m, radius=5, eps=1.0e-3)
                        ref_m = np.clip((ref_m - 0.18) / 0.58, 0.0, 1.0) * (1.0 - total_diver[py1:py2, px1:px2])
                        total_marine[py1:py2, px1:px2] = np.maximum(total_marine[py1:py2, px1:px2], ref_m)
                        marine_species_found.append(sp_cn)

            # 2.5 Fallback Tier-2 Fish School Detection (for tiny distant fish silhouettes YOLOE < 10px might miss)
            occupied_so_far = np.clip(total_diver + total_marine, 0.0, 1.0)
            school_mask, fish_school_count = self._detect_fish_schools(
                raw_rgb,
                norm_rgb,
                img_f,
                bg_water,
                water_dev,
                occupied_so_far,
                ade_terrain,
                ade_ripple_noise,
                ui_mask,
                bubble_density_map,
            )
            if fish_school_count > 0:
                total_marine = np.maximum(total_marine, school_mask)
                marine_species_found.append("鱼群")

        # 2.6 Dual-Mode Fish School Engine (Mode B: Sardine Baitball Macro-Texture + Mode A: Jackfish Full-Frame Expansion)
        marine_subtype = "none"
        sardine_mask = self._detect_sardine_baitball(
            img_f, depth_refined, ui_mask, bubble_density_map, total_diver
        )
        if float(sardine_mask.mean()) >= 0.06:
            total_marine = np.maximum(total_marine, sardine_mask)
            # Strip confirmed sardine baitball (plus soft dark-underside halo) from ADE20K terrain
            # so a sardine wall is NEVER mislabeled as green coral reef!
            sard_halo = cv2.dilate(
                (sardine_mask > 0.25).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)),
            ).astype(np.float32)
            sard_halo = cv2.GaussianBlur(sard_halo, (0, 0), sigmaX=8.0)
            ade_terrain = ade_terrain * np.clip(1.0 - np.maximum(sardine_mask, sard_halo) * 1.25, 0.0, 1.0)
            marine_subtype = "sardine_baitball"
            if "沙丁鱼风暴" not in marine_species_found:
                marine_species_found.insert(0, "沙丁鱼风暴")
        elif yoloe_marine_count >= 3 or float(school_seed_from_pass_a.max()) > 0.25:
            jack_seeds = np.maximum(yoloe_marine_raw, school_seed_from_pass_a)
            jack_mask = self._segment_jackfish_school(
                img_f, depth_refined, water_dev, ade_terrain, jack_seeds, ui_mask, total_diver
            )
            if float(jack_mask.mean()) >= 0.08:
                total_marine = np.maximum(total_marine, jack_mask)
                marine_subtype = "jackfish_school"
                if "杰克鱼风暴" not in marine_species_found:
                    marine_species_found.insert(0, "杰克鱼风暴")

        # Ensure strict hierarchy: Divers > Marine Life > Coral Reef > Open Water (and zero masks on UI letterbox!)
        valid_f = (~ui_mask).astype(np.float32)
        total_diver = total_diver * valid_f
        diver_sum = np.maximum(total_skin + total_suit, 1e-5)
        skin_mask = total_diver * (total_skin / diver_sum)
        suit_mask = total_diver * (total_suit / diver_sum)
        marine_mask = total_marine * valid_f * (1.0 - total_diver)

        # 3. Coral Reef / Underwater Cliff Layer (ignores water bubbles, surface ripples, divers & whales!)
        occupied = np.clip(total_diver + marine_mask, 0.0, 1.0)
        terrain_clean = ade_terrain * np.clip(1.0 - ade_ripple_noise * 1.2, 0.0, 1.0) * (1.0 - occupied)
        # Filter out tiny isolated corner artifacts on terrain too
        t_bin = (terrain_clean > 0.28).astype(np.uint8)
        n_t, t_cc, t_stats, _ = cv2.connectedComponentsWithStats(t_bin, connectivity=8)
        valid_terrain = np.zeros((h, w), dtype=np.float32)
        for t_i in range(1, n_t):
            tx, ty, tbw, tbh, tarea = t_stats[t_i]
            if tarea < max(200, int(0.008 * h * w)):
                continue
            if self._is_corner_ui_badge(tx, ty, tbw, tbh, w, h):
                continue
            valid_terrain[t_cc == t_i] = 1.0

        valid_terrain = cv2.GaussianBlur(valid_terrain, (0, 0), sigmaX=6.0)
        reef_raw = np.clip((terrain_clean * np.clip(valid_terrain * 1.5, 0.0, 1.0) - 0.16) / 0.45, 0.0, 1.0)
        if reef_raw.max() > 0.1:
            # 3D Depth-Aware Foreground vs Background Reef Separation:
            # Distant seabed/abyssal rock (low depth_refined) belongs optically to the Background Water layer,
            # while near cliffs/corals (high depth_refined) stay in the Foreground Reef layer.
            reef_cand = reef_raw > 0.25
            if np.count_nonzero(reef_cand) >= 64:
                r_depths = depth_refined[reef_cand]
                r_p15, r_p85 = float(np.percentile(r_depths, 15)), float(np.percentile(r_depths, 85))
                bg_lo = 0.38
                fg_hi = 0.56
                # When a scene spans both near foreground cliffs and distant abyssal seabed,
                # tighten the cutoff cleanly between them so the far seabed merges completely into Background.
                if r_p85 > 0.65 and (r_p85 - r_p15) > 0.30:
                    bg_lo = max(bg_lo, min(0.46, r_p85 - 0.34))
                    fg_hi = max(bg_lo + 0.14, min(0.62, fg_hi + 0.04))
                # Geodesic cliff-crown depth propagation: backlit upper ridges of a foreground cliff
                # inherit foreground proximity along connected reef contours (~7.5% min-dim reach),
                # while distant seabed islands stay untouched in Background Water.
                r_cand_u8 = reef_cand.astype(np.uint8)
                fg_core = ((depth_refined >= fg_hi - 0.04) & reef_cand).astype(np.float32) * depth_refined
                if float(fg_core.max()) >= 0.50:
                    cur = fg_core.copy()
                    k_rad = max(4, int(round(min(h, w) * 0.012)))
                    k_geo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rad + 1, 2 * k_rad + 1))
                    for _ in range(6):
                        cur = cv2.dilate(cur, k_geo) * r_cand_u8
                    prop = cv2.GaussianBlur(np.maximum(depth_refined, cur * 0.96), (0, 0), sigmaX=2.5)
                    depth_refined = np.where(reef_cand, np.maximum(depth_refined, prop), depth_refined)

                depth_smooth = cv2.GaussianBlur(depth_refined, (0, 0), sigmaX=max(4.0, min(h, w) / 90.0))
                t_fg = np.clip((depth_smooth - bg_lo) / max(fg_hi - bg_lo, 1e-4), 0.0, 1.0)
                reef_fg_depth = t_fg * t_fg * (3.0 - 2.0 * t_fg)
                reef_raw = reef_raw * reef_fg_depth

            if reef_raw.max() > 0.1:
                reef_refined = guided_filter_color(img_f, reef_raw, radius=max(6, min(h, w) // 80), eps=1.2e-3)
                reef_mask = np.clip(reef_refined, 0.0, 1.0) * (1.0 - occupied)
            else:
                reef_mask = np.zeros((h, w), dtype=np.float32)
        else:
            reef_mask = np.zeros((h, w), dtype=np.float32)

        water_mask = np.clip(1.0 - total_diver - marine_mask - reef_mask, 0.0, 1.0)

        # 4. Pack RGBA textures
        mask_pack = np.stack(
            [
                np.round(skin_mask * 255.0).astype(np.uint8),
                np.round(suit_mask * 255.0).astype(np.uint8),
                np.round(reef_mask * 255.0).astype(np.uint8),
                np.round(depth_refined * 255.0).astype(np.uint8),
            ],
            axis=-1,
        )

        zeros_u8 = np.zeros((h, w), dtype=np.uint8)
        aux_pack = np.stack(
            [
                np.round(marine_mask * 255.0).astype(np.uint8),
                zeros_u8,
                zeros_u8,
                np.full((h, w), 255, dtype=np.uint8),
            ],
            axis=-1,
        )

        # 5. Optical Diagnostics & Subject Summary
        water_region = water_mask > 0.55
        if np.count_nonzero(water_region) < 50:
            water_region = np.ones((h, w), dtype=bool)

        w_rgb = img_f[water_region].mean(axis=0)
        red_retention = float(w_rgb[0] / max(0.5 * (w_rgb[1] + w_rgb[2]), 1e-4))
        red_loss_pct = float(np.clip((1.0 - red_retention) * 100.0, 0.0, 99.0))
        est_depth_m = round(float(np.clip(-np.log(max(red_retention, 0.03)) / 0.19, 1.5, 35.0)), 1)
        green_blue_ratio = float(w_rgb[1] / max(w_rgb[2], 1e-4))

        if green_blue_ratio > 1.02:
            water_type = "偏绿近岸/湖泊水体"
        elif green_blue_ratio > 0.78:
            water_type = "青蓝热带浅海"
        else:
            water_type = "深海钴蓝水体"

        summary_parts: List[str] = []
        if diver_count > 0:
            summary_parts.append(f"潜水员×{diver_count}")
        if marine_species_found:
            uniq = list(dict.fromkeys(marine_species_found))
            summary_parts.append(f"{'/'.join(uniq)}×{len(marine_species_found)}")
        if float(reef_mask.mean()) > 0.015:
            summary_parts.append("珊瑚礁/岩石地形")
        if not summary_parts:
            summary_parts.append("纯水体景观")

        elapsed_ms = int(round((time.time() - t0) * 1000))

        diver_area_ratio = float(total_diver.mean())
        marine_area_ratio = float(marine_mask.mean())
        reef_area_ratio = float(reef_mask.mean())
        if diver_count > 0 and (diver_area_ratio >= 0.005 or marine_area_ratio < diver_area_ratio * 4.0):
            hero_subject = "diver"
        elif marine_area_ratio > 0.02:
            hero_subject = "marine"
        elif reef_area_ratio > 0.05:
            hero_subject = "reef"
        else:
            hero_subject = "water"

        if marine_subtype == "none" and marine_area_ratio > 0.01:
            if any(k in "".join(marine_species_found) for k in ("鲸", "鲨", "蝠鲼", "鳐")):
                marine_subtype = "pelagic_giant"
            else:
                marine_subtype = "reef_life"

        valid_luma = (0.18 * img_f[:, :, 0] + 0.54 * img_f[:, :, 1] + 0.28 * img_f[:, :, 2])[~ui_mask]
        luma_p02, luma_p50, luma_p98 = [float(v) for v in np.percentile(valid_luma, [2, 50, 98])] if valid_luma.size > 0 else [0.02, 0.45, 0.95]
        green_cast = float(np.clip((w_rgb[1] - w_rgb[2]) / max(float(w_rgb[1] + w_rgb[2]), 0.08), -0.5, 0.8))

        return {
            "mask_pack": mask_pack,
            "aux_pack": aux_pack,
            "diagnostics": {
                "pipeline_version": 18,
                "hero_subject": hero_subject,
                "marine_subtype": marine_subtype,
                "scene_luma": round(float(valid_luma.mean()) if valid_luma.size > 0 else 0.45, 3),
                "luma_p02": round(luma_p02, 4),
                "luma_p50": round(luma_p50, 4),
                "luma_p98": round(luma_p98, 4),
                "green_cast": round(green_cast, 4),
                "width": w,
                "height": h,
                "inference_ms": elapsed_ms,
                "device": str(self.device).upper(),
                "estimated_depth_m": est_depth_m,
                "red_loss_pct": round(red_loss_pct, 1),
                "water_type": water_type,
                "water_rgb": [round(float(x), 3) for x in w_rgb],
                "detected_summary": " · ".join(summary_parts),
                "coverage": {
                    "skin_pct": round(float(skin_mask.mean() * 100.0), 2),
                    "suit_pct": round(float(suit_mask.mean() * 100.0), 2),
                    "marine_pct": round(float(marine_mask.mean() * 100.0), 2),
                    "reef_pct": round(float(reef_mask.mean() * 100.0), 2),
                    "water_pct": round(float(water_mask.mean() * 100.0), 2),
                },
            },
        }
