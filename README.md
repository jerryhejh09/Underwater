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
  <strong>AI-Powered 5-Layer Semantic + 3D Depth Underwater Photo Grading Studio (v13)</strong><br/>
  <strong>面向水下摄影师的 AI 五层语义与 3D 景深虚拟闪光灯调色工作室（v13）</strong>
</p>

<p align="center">
  <a href="#-中文文档">中文文档</a> •
  <a href="#-english-documentation">English</a> •
  <a href="./docs/UNDERWATER_GRADING_RESEARCH.md">研究报告与算法白皮书 / Research &amp; Algorithms</a> •
  <a href="#-快速开始--quick-start">快速开始 / Quick Start</a> •
  <a href="#-快捷键--shortcuts">快捷键 / Shortcuts</a>
</p>

---

## 🇨🇳 中文文档

### 项目简介
**AquaStrobe AI** 是一款专为自由潜、水肺与水下生态摄影师打造的 **AI 虚拟水下闪光灯（Virtual Underwater Strobe）** 调色工作室。  
针对真实水下摄影中红光随深度指数衰减、悬浮物后向散射发灰、以及「大背景小人物」容易调出“抠图贴纸感”等痛点，AquaStrobe AI 将 **Sea-thru 水下物理光学模型**、**大师级水下后期美学（清澈玻璃海 & Martin Zapanta 宏大深蓝）** 与 **五层离线视觉 AI 引擎**结合，在浏览器端通过 **WebGL2 60fps 实时着色器**完成电影级分层布光与净水调色。

> 📘 **深度研究与算法文档**：完整的光学原理、Martin Zapanta 原作像素级拆解、v13 着色器数学设计及 2K–7K 野生原片实测复盘详见 [docs/UNDERWATER_GRADING_RESEARCH.md](docs/UNDERWATER_GRADING_RESEARCH.md)。

### 核心功能（v13）
- **五层语义 + 3D 景深自动识别（支持多潜水员、多生物与鱼群）**
  1. **裸露皮肤层（Bare Skin + Ambient Water Wrap）**：还原自然立体的古铜/清透水下肤色，并在阴影与轮廓边缘融合真实环境水色反光，彻底告别“抠图贴纸感”。
  2. **任意色潜服与潜具层（Any-Color Wetsuit & Dive Gear）**：兼容黑/白/银/彩色湿衣、比基尼、面镜与长脚蹼；清澈模式下保暗部装备纹理，暗调模式下沉稳墨黑不发灰。
  3. **物种感知海洋生物与鱼群层（Species-Aware Marine Life）**：融合开放词表像素级实例分割（`YOLOE-11s-seg-pf`）与 `MobileNetV3` 物种仲裁，精准分离蓝鲸、蓝鲨、海龟、蝠鲼与杰克鱼/沙丁鱼风暴；**冷银远洋生物保持清冷银蓝金属光泽（绝不偏褐）**，暖彩生物按深度温和还原鲜活暖色，鱼群缝隙保留通透蓝水。
  4. **珊瑚礁与悬崖地形层（Coral Reef / Slate Cliff）**：支持按实际水体红光亏损比例唤醒多彩珊瑚（带亮白沙地/高光防染粉保护），以及大场景下低饱和冷灰蓝悬崖与深渊自然融合。
  5. **自适应清澈水体层（Crystal Water & Dual-Depth Gradient）**：基于原片 `p02 / p50 / p98` 亮度分位点与 `green_cast` 自动黑白场净水，将浑浊绿水干净转向蒂芙尼蓝/宝石蓝，并支持**顶青底靛（亮度 + 色相）双重深海纵深渐变**与开阔水体微降噪。
- **智能构图尺度匹配（Scale-Aware Auto-Preset）**
  - **大背景 + 小人物**（如悬崖自由潜、浩瀚深海远景）→ 自动匹配 **Martin Zapanta 宏大深蓝**；
  - **远洋巨物 / 鱼群** → 自动匹配 **深蓝巨物同框**；
  - **近景珊瑚 / 海龟 / 生态微距 / 人像** → 自动匹配 **清澈玻璃海（推荐）**。
- **五种风格体积丁达尔光束（Volumetric Tyndall Engine）**
  - 内置**缝隙放射光**、**天坑垂直光瀑**、**手电/潜艇聚光**、**浅滩暖金阳光**、**深海柔和光柱** 5 种光学风格，支持画布内外自由拖拽光源锚点与 14 步物理光线遮挡。
- **专业暗房级交互体验**
  - 支持主流相机 RAW（`.ORF` / `.ARW` / `.CR2` / `.CR3` / `.DNG` / `.NEF` / `.RW2`）与 JPG / PNG / WebP；
  - 支持 **Mac 触控板双指捏合缩放（50%–500%）与双指平移**、卷帘对比、五层蒙版透视检查（`O` 键）与无损 PNG 导出。

### 核心算法与技术架构
| 模块 | 技术栈、模型与核心算法 |
| :--- | :--- |
| **前端实时渲染** | React 18 + TypeScript + Vite + 原生 WebGL2（GLSL ES 3.00）：Auto-Levels 黑白场净水 · 双维度顶青底靛水体渐变 · 皮肤 Ambient Water Wrap · 物种感知银蓝/暖彩分离 · Filmic 高光滚降 |
| **后端推理服务** | FastAPI + Uvicorn + PyTorch（自动适配 Apple Silicon `MPS` / CUDA / CPU）+ `rawpy` + OpenCV Guided Filter |
| **本地离线 AI 模型（~280 MB）** | `Depth-Anything-V2-Small`（3D 景深）· `YOLOE-11s-seg-pf`（开放词表实例分割 + 气泡/重叠过滤）· `SegFormer-B2-Clothes`（双角度人体部位/潜具拆解）· `SegFormer-B0-ADE20K`（水体/地形）· `MobileNetV3-Large`（蓝鲨/鲸豚/海龟物种仲裁） |
| **云端免费部署兼容** | 内置 `app.py`（自动适配魔搭创空间 ModelScope Studio `sdk=gradio` 全屏无边框挂载 + 国内 `hf-mirror.com` 镜像源）与多阶段 `Dockerfile` |

---

## 🇺🇸 English Documentation

### Overview
**AquaStrobe AI (v13)** is a local-first, photographer-grade **Virtual Underwater Strobe & Semantic Grading Studio** for freediving, scuba, and marine wildlife photography.  
Combining insights from the **Sea-thru underwater optical physics model**, **pro Lightroom/Capture One underwater workflows**, and **Martin Zapanta's grand-scale freediving aesthetic**, AquaStrobe AI decomposes every photo into **5 semantic layers + a 3D depth map** using lightweight offline models and grades them at **60fps in WebGL2**.

> 📘 **Full Research & Algorithm Whitepaper**: See [docs/UNDERWATER_GRADING_RESEARCH.md](docs/UNDERWATER_GRADING_RESEARCH.md) for the complete optical physics study, Martin Zapanta quantitative color breakdown, v13 shader formulas, and 2K–7K wild photo benchmark findings.

### Key Features (v13)
- **5-Layer Semantic + 3D Depth Segmentation (Multi-Diver, Pelagic Giants & Fish Schools)**
  1. **Bare Skin + Ambient Water Wrap**: Reconstructs natural warm bronze/fair underwater skin while blending realistic ambient water spill into shadows and silhouette edges—eliminating the artificial "cutout sticker" look.
  2. **Any-Color Wetsuit & Dive Gear**: Restores black, white, silver, or colored wetsuits, swimwear, masks, and fins; preserves gear shadow detail in bright presets and rich velvety ink-black in moody grand-scale presets.
  3. **Species-Aware Marine Life & Fish Schools**: Combines `YOLOE-11s-seg-pf` open-vocabulary pixel segmentation with `MobileNetV3` species arbitration (preventing blue sharks/whales from being misclassified as divers) and bubble-bokeh rejection. Preserves sleek metallic **sapphire-silver sheen** on pelagic species (zero muddy-brown cast) while reviving vivid warm tones on turtles & reef fish.
  4. **Coral Reef & Underwater Cliffs**: Depth-aware Sea-thru warm coral restoration proportional to actual water red-loss (with white-sand highlight protection), plus desaturated cool slate-blue cliffs for grand-scale freediving shots.
  5. **Crystal-Clear Luminous Water**: Auto-levels dynamic range from scene `p02/p50/p98` percentiles, rotates murky green casts cleanly into turquoise/sapphire, applies a **dual-dimension (luminance + hue) top-to-abyss gradient**, and gently denoises open water so sharp subjects pop.
- **Scale-Aware Auto-Preset**: Automatically selects **Martin Zapanta Grand-Scale Blue** for small divers in vast cliff/ocean frames, **Pelagic Giant** for open-water sharks/whales/schools, and **Crystal Natural** for close-up reefs, turtles, and portraits.
- **5-Style Volumetric Underwater Tyndall Engine**: Radial Sunburst, Cenote Light Curtain, Spotlight Cone, Tropical Warm Sunbeams, and Deep-Water Soft Shafts—with off-canvas draggable light origin and 14-step ray-marched occlusion.
- **Pro Studio Workflow**: Camera RAW (`.ORF`, `.ARW`, `.CR2`, `.CR3`, `.DNG`, `.NEF`, `.RW2`) + JPG/PNG/WebP, native macOS trackpad pinch-to-zoom (`50%–500%`) & pan, split-curtain compare, 5-layer mask X-Ray (`O`), and full-res PNG export.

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
pip install -r requirements.txt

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
- `http://127.0.0.1:8000` (本地统一入口 / Unified Local Studio)

### 4. 云端免费部署（魔搭社区创空间 / ModelScope Studio）
项目根目录已内置 `app.py` 与 `requirements.txt`：
- 在魔搭创空间选择 **免费 CPU（2 vCPU / 16 GB）** + `sdk: gradio`，入口文件保持 `app.py`；
- `app.py` 会自动使用国内 `https://hf-mirror.com` 镜像源，并通过正版 `gr.mount_gradio_app` 全屏无边框嵌入完整的 React + WebGL2 调色台。

### 5. 运行自动化回归测试 / Automated Tests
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
├── app.py                   # ModelScope Studio / Docker unified entrypoint (port 7860)
├── requirements.txt         # Root Python dependencies (NumPy 1.26 / OpenCV ABI safe)
├── Dockerfile               # Multi-stage China-mirror Docker build
├── docs/
│   └── UNDERWATER_GRADING_RESEARCH.md  # Optical physics, Martin Zapanta study & v13 algorithms
├── backend/
│   ├── main.py              # FastAPI server & static frontend mount (/studio & /)
│   ├── pipeline.py          # v12/v13 5-layer semantic + 3D depth + YOLOE + species arbitration
│   ├── test_suite.py        # Multi-scenario & API automated regression tests
│   └── requirements.txt     # Backend Python dependencies
├── frontend/
│   └── src/
│       ├── App.tsx          # Studio UI, scale-aware auto-preset, trackpad zoom/pan
│       ├── webglRenderer.ts # WebGL2 v13 crystal/Martin Zapanta shader + 5-style Tyndall
│       ├── presets.ts       # Crystal Natural, Martin Zapanta Grand-Scale & ocean presets
│       └── styles.css       # Darkroom studio styling
├── samples/                 # Built-in freediving sample & Martin Zapanta reference
└── start.sh                 # One-command local launcher
```
