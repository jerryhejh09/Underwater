---
title: AquaStrobe AI
emoji: 🌊
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
short_description: AI 5-layer semantic underwater virtual strobe studio
---

# AquaStrobe AI — Underwater Virtual Strobe & Semantic Grading Studio

<p align="center">
  <strong>AI-Powered 5-Layer Semantic + 3D Depth Underwater Photo Grading Studio</strong><br/>
  <strong>面向水下摄影师的 AI 五层语义与 3D 景深虚拟闪光灯调色工作室</strong>
</p>

<p align="center">
  <a href="#-中文文档">中文文档</a> •
  <a href="#-english-documentation">English</a> •
  <a href="#-快速开始--quick-start">快速开始 / Quick Start</a> •
  <a href="#-快捷键--shortcuts">快捷键 / Shortcuts</a>
</p>

---

## 🇨🇳 中文文档

### 项目简介
**AquaStrobe AI** 是一款专为自由潜、水肺与水下生态摄影师打造的 **AI 虚拟水下闪光灯（Virtual Underwater Strobe）** 调色工具。  
在真实水下拍摄中，海水会迅速吸收红光、产生青绿偏色和悬浮物灰雾；仅靠全局拉白平衡往往会把深蓝海水拉紫、或把暗部压成死黑。

AquaStrobe AI 通过本地离线轻量级视觉引擎，自动将水下照片拆解为 **5 个独立语义层 + 3D 距离衰减景深图**，并在浏览器端通过 **WebGL2 60fps 实时着色器**模拟真实双闪光灯 + 高速快门压暗背景的摄影布光逻辑。

### 核心功能
- **五层语义 + 3D 景深自动识别（支持多主体与鱼群）**
  1. **裸露皮肤层（Bare Skin）**：还原自然立体的阳光古铜/蜜桃水下肤色，支持多潜水员、倒立/横游姿态，与潜具零重叠。
  2. **任意色潜服与潜具层（Any-Color Wetsuit & Dive Gear）**：兼容黑/白/银/彩色湿衣、比基尼、面镜、水下相机支架与长脚蹼，去除水色偏色且高光绝不偏橙。
  3. **海洋生物与鱼群层（Marine Life & Fish Schools）**：融合开放词表像素级实例分割（`YOLOE-11s-seg-pf`），精准识别蓝鲸、鲨鱼、海龟、蝠鲼、杰克鱼/沙丁鱼风暴，支持**银鳞金属反光（Silver Sheen）**质感与像素级鱼缝隙保蓝水。
  4. **珊瑚礁与岩石地形层（Coral Reef / Rock）**：独立控制前景去青绿与冷峻岩石 / 绚丽珊瑚风格，带 3D 闪光灯平方反比衰减（远景自然隐入深蓝）。
  5. **环境海水与净水层（Ambient Water）**：独立模拟相机高速快门压暗背景，具备原片亮度自适应防死黑保护，同时自动过滤气泡云与手机录屏黑边。
- **视觉主角最亮原则（Hero Subject Focus）**
  - 自动识别画面主角（`潜水员` / `海洋生物` / `珊瑚礁`），确保人眼第一眼落在最亮、最通透的主体上，并支持一键手动切换主角焦点。
- **五种风格体积丁达尔光束（Volumetric Tyndall Engine）**
  - 内置**缝隙放射光**、**天坑垂直光瀑**、**手电/潜艇聚光**、**浅滩暖金阳光**、**深海柔和光柱** 5 种光学风格；
  - 支持在画布内外直接拖拽光源锚点，带基于 AI 蒙版的真实物理光线步进遮挡（Ray-Marching Occlusion）。
- **专业暗房级交互体验**
  - 支持主流相机 RAW（`.ORF` / `.ARW` / `.CR2` / `.CR3` / `.DNG` / `.NEF` / `.RW2`）与 JPG / PNG / WebP；
  - 支持 **Mac 触控板双指捏合缩放（50%–500%）与双指平移**、卷帘实时对比、手工精修参考图对比、五层蒙版透视检查（`O` 键）与无损 PNG 导出。

### 技术架构
| 模块 | 技术栈与模型 |
| :--- | :--- |
| **前端实时渲染** | React 18 + TypeScript + Vite + 原生 WebGL2 GLSL ES 3.00 管线 |
| **后端推理服务** | FastAPI + Uvicorn + PyTorch（自动适配 Apple Silicon `MPS` / CUDA / CPU）+ `rawpy` |
| **本地离线 AI 模型** | `Depth-Anything-V2-Small`（3D 景深）· `YOLOE-11s-seg-pf`（开放词表实例分割）· `SegFormer-B2-Clothes`（人体部位/潜具拆解）· `SegFormer-B0-ADE20K`（水体/地形）· `MobileNetV3-Large`（海洋生物校验） |

---

## 🇺🇸 English Documentation

### Overview
**AquaStrobe AI** is a local-first, photographer-grade **Virtual Underwater Strobe** studio built for freediving, scuba, and marine wildlife photography.  
Instead of global white-balance hacks that turn deep ocean water purple or crush shadows into muddy black, AquaStrobe AI automatically decomposes every underwater image into **5 semantic layers + a 3D proximity depth map**, then runs a **60fps WebGL2 physically-inspired strobe & shutter pipeline** in the browser.

### Key Features
- **5-Layer Semantic + 3D Depth Segmentation (Multi-Diver, Multi-Marine & Fish Schools)**
  1. **Bare Skin**: Reconstructs natural warm bronze/fair skin tones with zero-overlap seam snapping against wetsuits and dive gear—even for upside-down or multiple divers.
  2. **Any-Color Wetsuit & Dive Gear**: Restores black, white, silver, or colored wetsuits, swimwear, masks, camera rigs, and long freediving fins without orange highlight casts.
  3. **Marine Life & Fish Schools**: Powered by open-vocabulary pixel-accurate instance segmentation (`YOLOE-11s-seg-pf`) to isolate whales, sharks, sea turtles, rays, and schooling jackfish/sardines—complete with **metallic platinum-silver scale sheen** while keeping inter-fish water deep sapphire blue.
  4. **Coral Reef & Underwater Terrain**: Independent green-cast neutralization, cool slate rock vs. vibrant coral control, and 3D inverse-square strobe falloff.
  5. **Ambient Water Shutter**: Independent shutter darkening with scene-adaptive dark-photo protection, backscatter dehaze, air-bubble rejection, and automatic screenshot letterbox filtering.
- **Subject-First Visual Hierarchy (Hero Focus)**
  - Automatically detects the primary hero (`Diver` / `Marine Life` / `Coral Reef`) so the viewer's eye lands on the brightest, clearest subject first—with one-click manual override.
- **5-Style Volumetric Underwater Tyndall Engine**
  - Includes **Radial Sunburst**, **Cenote Light Curtain**, **Submersible/Torch Spotlight Cone**, **Tropical Warm Sunbeams**, and **Deep-Water Soft Shafts**;
  - Supports dragging the light origin anywhere **inside or outside the photo frame**, with real ray-marched occlusion cast by divers, marine life, and cliffs.
- **Pro Studio Workflow**
  - Supports Camera RAW (`.ORF`, `.ARW`, `.CR2`, `.CR3`, `.DNG`, `.NEF`, `.RW2`) and JPG/PNG/WebP;
  - Native **macOS trackpad two-finger pinch-to-zoom (50%–500%) & two-finger pan**, split-curtain comparison, 5-layer mask X-Ray inspector (`O`), and lossless full-resolution PNG export.

### Architecture
- **Frontend**: React 18 + TypeScript + Vite + custom WebGL2 (`GLSL ES 3.00`) shader engine.
- **Backend**: FastAPI + Uvicorn + PyTorch (`MPS` / `CUDA` / `CPU`) + OpenCV Guided Filtering + `rawpy`.
- **Offline Models**: `Depth-Anything-V2-Small-hf`, `YOLOE-11s-seg-pf`, `mattmdjaga/segformer_b2_clothes`, `nvidia/segformer-b0-finetuned-ade-512-512`, `torchvision` `MobileNetV3-Large`.

---

## 🚀 快速开始 / Quick Start

### 1. 环境准备 / Prerequisites
- Python `3.10+`
- Node.js `18+`
- macOS Apple Silicon (MPS), NVIDIA CUDA, or CPU

### 2. 安装依赖 / Install Dependencies
```bash
# Backend
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# Frontend
cd frontend
npm install
npm run build
cd ..
```

### 3. 一键启动 / Launch Studio
```bash
chmod +x start.sh
./start.sh
```
启动后在浏览器打开 / Open in your browser:
- `http://127.0.0.1:8000` (统一入口 / Unified Backend + Built Frontend)

> **提示 / Note**: 首次运行会自动将轻量 AI 模型缓存至 `backend/.models_cache/`，之后可完全离线运行。  
> First launch caches the lightweight models under `backend/.models_cache/` for fast offline inference thereafter.

### 4. 运行自动化回归测试 / Automated Tests
```bash
backend/.venv/bin/python backend/test_suite.py
```

---

## ⌨️ 快捷键 / Shortcuts

| 按键 / 手势 (Key / Gesture) | 功能说明 (Action) |
| :--- | :--- |
| `O` | 开关五层 AI 蒙版透视检查 (Toggle 5-Layer Mask X-Ray Overlay) |
| 长按 `Space` (Hold `Space`) | 临时按住查看未调色原片 (Peek Original RAW Input) |
| Mac 双指捏合 / `+` `-` | 画布无级缩放 `50%–500%` (Pinch-to-Zoom on macOS Trackpad) |
| Mac 双指滑动 / `Option + 拖拽` | 放大状态下平移画布 (Pan Zoomed Canvas) |
| 双击画布 (Double-Click) | 在 `100%` 适应窗口与 `200%` 细节视图间切换 (Toggle 100% / 200%) |
| `0` | 一键复位画布缩放与位置 (Reset Zoom & Pan) |

---

## 📁 目录结构 / Project Structure

```text
Underwater/
├── backend/
│   ├── main.py              # FastAPI server & static frontend mount
│   ├── pipeline.py          # 5-layer semantic + 3D depth + YOLOE AI engine
│   ├── test_suite.py        # Multi-scenario & API automated regression tests
│   └── requirements.txt     # Python dependencies
├── frontend/
│   └── src/
│       ├── App.tsx          # Studio UI, trackpad zoom/pan, draggable light pin
│       ├── webglRenderer.ts # WebGL2 5-layer strobe + 5-style Tyndall shader
│       ├── presets.ts       # Ocean lighting presets & Tyndall style configs
│       └── styles.css       # Darkroom studio styling
├── samples/                 # Built-in freediving sample & manual reference
└── start.sh                 # One-command launcher
```
