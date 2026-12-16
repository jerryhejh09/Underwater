import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  Sun,
  Waves,
  Sparkles,
  Upload,
  Download,
  Eye,
  Layers,
  RotateCcw,
  Zap,
  Compass,
  Fish,
  Crosshair,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { GradingParams, HeroFocus, PRESETS, TYNDALL_STYLES, TyndallStyle } from './presets';
import { MaskInspectMode, UnderwaterWebGLRenderer } from './webglRenderer';

type NumericGradingKey = Exclude<keyof GradingParams, 'sunStyle' | 'heroFocus'>;

interface Diagnostics {
  width: number;
  height: number;
  inference_ms: number;
  device: string;
  estimated_depth_m: number;
  red_loss_pct: number;
  water_type: string;
  water_rgb: number[];
  hero_subject?: 'diver' | 'marine' | 'reef' | 'water';
  marine_subtype?: 'none' | 'jackfish_school' | 'sardine_baitball' | 'pelagic_giant' | 'reef_life';
  scene_luma?: number;
  luma_p02?: number;
  luma_p50?: number;
  luma_p98?: number;
  green_cast?: number;
  detected_summary?: string;
  coverage: {
    skin_pct: number;
    suit_pct?: number;
    wetsuit_pct?: number;
    marine_pct?: number;
    reef_pct: number;
    water_pct: number;
  };
}

interface AnalyzeResponse {
  jobId: string;
  title: string;
  rawUrl: string;
  maskUrl: string;
  auxUrl?: string | null;
  referenceUrl: string | null;
  diagnostics: Diagnostics;
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<UnderwaterWebGLRenderer | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [scene, setScene] = useState<AnalyzeResponse | null>(null);
  const [canvasBox, setCanvasBox] = useState<{ width: number; height: number } | null>(null);
  const [zoom, setZoom] = useState<number>(1.0);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);
  const panStartRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const zoomRef = useRef<number>(1.0);
  const gestureStartZoomRef = useRef<number>(1.0);
  const [loadingText, setLoadingText] = useState<string | null>('正在启动 AI 水下五层视觉引擎并加载样片...');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activePresetId, setActivePresetId] = useState<string>(PRESETS[0].id);
  const [params, setParams] = useState<GradingParams>({ ...PRESETS[0].params });

  const [compareMode, setCompareMode] = useState<0 | 1 | 2>(0);
  const [splitPos, setSplitPos] = useState<number>(0.22);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [isDraggingLight, setIsDraggingLight] = useState<boolean>(false);
  const [showLightHandle, setShowLightHandle] = useState<boolean>(true);
  const [inspectMode, setInspectMode] = useState<MaskInspectMode>('none');
  const [holdingOriginal, setHoldingOriginal] = useState<boolean>(false);

  useEffect(() => {
    if (!canvasRef.current) return;
    try {
      rendererRef.current = new UnderwaterWebGLRenderer(canvasRef.current);
    } catch (err: any) {
      setErrorMsg(err.message || 'WebGL2 初始化失败');
      setLoadingText(null);
      return;
    }

    (async () => {
      try {
        setLoadingText('AI 正在识别人物皮肤、任意色潜服、海洋生物、礁石与 3D 景深...');
        const resp = await fetch('/api/sample');
        if (!resp.ok) throw new Error(`后端接口返回 ${resp.status}`);
        const data: AnalyzeResponse = await resp.json();
        await rendererRef.current!.loadScene(
          data.rawUrl,
          data.maskUrl,
          data.auxUrl,
          data.referenceUrl,
          data.diagnostics.water_rgb,
          data.diagnostics.scene_luma,
          data.diagnostics.hero_subject,
          {
            lumaP02: data.diagnostics.luma_p02,
            lumaP50: data.diagnostics.luma_p50,
            lumaP98: data.diagnostics.luma_p98,
            greenCast: data.diagnostics.green_cast,
            marineSubtype: data.diagnostics.marine_subtype,
          }
        );
        setScene(data);
        // Smart Scale-Aware Auto-Preset on initial sample load:
        // Small diver (<3.5%) inside a vast cliff/ocean scene -> Martin Zapanta Grand-Scale aesthetic!
        const sampleDiverPct = (data.diagnostics.coverage.skin_pct ?? 0) + (data.diagnostics.coverage.suit_pct ?? data.diagnostics.coverage.wetsuit_pct ?? 0);
        if (sampleDiverPct > 0.3 && sampleDiverPct < 3.8 && (data.diagnostics.coverage.reef_pct > 15.0 || data.diagnostics.coverage.water_pct > 85.0)) {
          const mz = PRESETS.find((p) => p.id === 'cinematic_freedive');
          if (mz) {
            setActivePresetId(mz.id);
            setParams({ ...mz.params });
          }
        }
        setLoadingText(null);
      } catch (err: any) {
        setErrorMsg(err.message || '加载样片失败');
        setLoadingText(null);
      }
    })();

    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!rendererRef.current || !scene) return;
    const effectiveSplit = holdingOriginal ? 1.0 : splitPos;
    const effectiveCompare = holdingOriginal ? 0 : compareMode;
    rendererRef.current.render(params, {
      splitPos: effectiveSplit,
      compareMode: effectiveCompare,
      inspectMode,
    });
  }, [params, splitPos, compareMode, inspectMode, holdingOriginal, scene]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === 'o' || e.key === 'O') {
        setInspectMode((prev) => (prev === 'none' ? 'composite' : 'none'));
      } else if (e.code === 'Space') {
        e.preventDefault();
        setHoldingOriginal(true);
      } else if (e.key === '0') {
        setZoom(1.0);
        setPan({ x: 0, y: 0 });
      } else if (e.key === '=' || e.key === '+') {
        setZoom((z) => Math.min(5.0, +(z * 1.25).toFixed(3)));
      } else if (e.key === '-' || e.key === '_') {
        setZoom((z) => {
          const next = Math.max(0.5, +(z / 1.25).toFixed(3));
          if (next <= 1.0) setPan({ x: 0, y: 0 });
          return next;
        });
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        setHoldingOriginal(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    if (!wrapperRef.current) return;
    const rect = wrapperRef.current.getBoundingClientRect();
    const ratio = (clientX - rect.left) / Math.max(rect.width, 1);
    setSplitPos(Math.min(0.98, Math.max(0.02, ratio)));
  }, []);

  const updateLightFromClientPos = useCallback((clientX: number, clientY: number) => {
    if (!wrapperRef.current) return;
    const rect = wrapperRef.current.getBoundingClientRect();
    // Allow dragging light origin OUTSIDE the photo frame ([-0.55, 1.55])!
    const rx = Math.min(1.55, Math.max(-0.55, (clientX - rect.left) / Math.max(rect.width, 1)));
    const ry = Math.min(1.55, Math.max(-0.55, (clientY - rect.top) / Math.max(rect.height, 1)));
    setParams((prev) => ({ ...prev, sunOriginX: rx, sunOriginY: ry }));
  }, []);

  useEffect(() => {
    if (!isDraggingSplit) return;
    const onMove = (e: MouseEvent) => updateSplitFromClientX(e.clientX);
    const onUp = () => setIsDraggingSplit(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [isDraggingSplit, updateSplitFromClientX]);

  useEffect(() => {
    if (!isDraggingLight) return;
    const onMove = (e: MouseEvent) => updateLightFromClientPos(e.clientX, e.clientY);
    const onUp = () => setIsDraggingLight(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [isDraggingLight, updateLightFromClientPos]);

  useEffect(() => {
    zoomRef.current = zoom;
  }, [zoom]);

  useEffect(() => {
    if (!isPanning) return;
    const onMove = (e: MouseEvent) => {
      if (!panStartRef.current) return;
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      setPan({ x: panStartRef.current.panX + dx, y: panStartRef.current.panY + dy });
    };
    const onUp = () => {
      setIsPanning(false);
      panStartRef.current = null;
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [isPanning]);

  // Native Mac Trackpad two-finger pinch-to-zoom (Chrome/Arc/Edge wheel+ctrlKey & Safari gesture events) + two-finger pan
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const applyZoomAroundPoint = (nextZoomRaw: number, clientX: number, clientY: number) => {
      const prevZoom = zoomRef.current;
      const nextZoom = Math.min(5.0, Math.max(0.5, nextZoomRaw));
      if (Math.abs(nextZoom - prevZoom) < 0.0005) return;
      zoomRef.current = nextZoom;
      const rect = stage.getBoundingClientRect();
      const cx = clientX - (rect.left + rect.width * 0.5);
      const cy = clientY - (rect.top + rect.height * 0.5);
      const ratio = nextZoom / prevZoom;
      setZoom(nextZoom);
      if (nextZoom <= 1.0) {
        setPan({ x: 0, y: 0 });
      } else {
        setPan((p) => ({
          x: cx - (cx - p.x) * ratio,
          y: cy - (cy - p.y) * ratio,
        }));
      }
    };

    const onWheel = (e: WheelEvent) => {
      // Mac trackpad two-finger pinch fires wheel with ctrlKey=true; also support Cmd+wheel
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const factor = Math.exp(-e.deltaY * 0.01);
        applyZoomAroundPoint(zoomRef.current * factor, e.clientX, e.clientY);
        return;
      }
      // When zoomed in (> 100%), Mac trackpad two-finger scroll pans smoothly!
      if (zoomRef.current > 1.01) {
        e.preventDefault();
        setPan((p) => ({ x: p.x - e.deltaX, y: p.y - e.deltaY }));
        return;
      }
      // Standard mouse wheel zoom (vertical notch scroll when not panning)
      if (Math.abs(e.deltaX) < 1 && Math.abs(e.deltaY) >= 20) {
        e.preventDefault();
        const factor = Math.exp(-e.deltaY * 0.0025);
        applyZoomAroundPoint(zoomRef.current * factor, e.clientX, e.clientY);
      }
    };

    // Safari macOS native trackpad pinch events (gesturestart / gesturechange)
    const onGestureStart = (e: any) => {
      e.preventDefault();
      gestureStartZoomRef.current = zoomRef.current;
    };
    const onGestureChange = (e: any) => {
      e.preventDefault();
      const scale = typeof e.scale === 'number' ? e.scale : 1.0;
      const cx = typeof e.clientX === 'number' ? e.clientX : stage.getBoundingClientRect().left + stage.clientWidth / 2;
      const cy = typeof e.clientY === 'number' ? e.clientY : stage.getBoundingClientRect().top + stage.clientHeight / 2;
      applyZoomAroundPoint(gestureStartZoomRef.current * scale, cx, cy);
    };
    const onGestureEnd = (e: any) => {
      e.preventDefault();
    };

    stage.addEventListener('wheel', onWheel, { passive: false });
    stage.addEventListener('gesturestart', onGestureStart as EventListener, { passive: false });
    stage.addEventListener('gesturechange', onGestureChange as EventListener, { passive: false });
    stage.addEventListener('gestureend', onGestureEnd as EventListener, { passive: false });
    return () => {
      stage.removeEventListener('wheel', onWheel);
      stage.removeEventListener('gesturestart', onGestureStart as EventListener);
      stage.removeEventListener('gesturechange', onGestureChange as EventListener);
      stage.removeEventListener('gestureend', onGestureEnd as EventListener);
    };
  }, []);

  // Keep .canvas-wrapper & .webgl-canvas strictly matched to image aspect ratio (zero letterbox gap)
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !scene) return;
    const imgW = scene.diagnostics.width;
    const imgH = scene.diagnostics.height;
    if (!imgW || !imgH) return;

    const recompute = () => {
      const rect = stage.getBoundingClientRect();
      // Keep generous dark stage margin around canvas so off-canvas light origin can be dragged freely
      const availW = Math.max(rect.width - 96, 140);
      const availH = Math.max(rect.height - 80, 140);
      const scale = Math.min(availW / imgW, availH / imgH);
      setCanvasBox({
        width: Math.max(1, Math.round(imgW * scale)),
        height: Math.max(1, Math.round(imgH * scale)),
      });
    };

    recompute();
    const ro = new ResizeObserver(recompute);
    ro.observe(stage);
    return () => ro.disconnect();
  }, [scene]);

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !rendererRef.current) return;
    setErrorMsg(null);
    setLoadingText(`正在智能识别「${file.name}」中的潜水员、潜服潜具、海洋生物与珊瑚礁...`);

    try {
      const formData = new FormData();
      formData.append('file', file);
      const resp = await fetch('/api/analyze', { method: 'POST', body: formData });
      if (!resp.ok) throw new Error(`上传分析失败 (${resp.status})`);
      const data: AnalyzeResponse = await resp.json();
      await rendererRef.current.loadScene(
        data.rawUrl,
        data.maskUrl,
        data.auxUrl,
        data.referenceUrl,
        data.diagnostics.water_rgb,
        data.diagnostics.scene_luma,
        data.diagnostics.hero_subject,
        {
          lumaP02: data.diagnostics.luma_p02,
          lumaP50: data.diagnostics.luma_p50,
          lumaP98: data.diagnostics.luma_p98,
          greenCast: data.diagnostics.green_cast,
          marineSubtype: data.diagnostics.marine_subtype,
        }
      );
      setScene(data);
      // Smart Scale & Species-Aware Auto-Preset Selection:
      const diverPct = (data.diagnostics.coverage.skin_pct ?? 0) + (data.diagnostics.coverage.suit_pct ?? data.diagnostics.coverage.wetsuit_pct ?? 0);
      const marinePct = data.diagnostics.coverage.marine_pct ?? 0;
      const reefPct = data.diagnostics.coverage.reef_pct ?? 0;
      const waterPct = data.diagnostics.coverage.water_pct ?? 0;
      const subtype = data.diagnostics.marine_subtype;
      let autoPresetId = 'crystal_natural';
      if (subtype === 'jackfish_school') {
        autoPresetId = 'jackfish_storm';
      } else if (subtype === 'sardine_baitball') {
        autoPresetId = 'sardine_baitball';
      } else if (marinePct > 2.0 && reefPct < 3.0) {
        autoPresetId = 'pelagic_giant';
      } else if (diverPct > 0.3 && diverPct < 3.8 && (reefPct > 15.0 || waterPct > 85.0)) {
        autoPresetId = 'cinematic_freedive';
      }
      const chosen = PRESETS.find((p) => p.id === autoPresetId);
      if (chosen) {
        setActivePresetId(chosen.id);
        setParams({ ...chosen.params });
      }
      if (!data.referenceUrl && compareMode === 1) {
        setCompareMode(0);
      }
      setSplitPos(0.45);
      setInspectMode('none');
      setZoom(1.0);
      setPan({ x: 0, y: 0 });
    } catch (err: any) {
      setErrorMsg(err.message || '图片处理出错');
    } finally {
      setLoadingText(null);
      e.target.value = '';
    }
  };

  const handleApplyPreset = (presetId: string) => {
    const found = PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setActivePresetId(found.id);
    setParams({ ...found.params });
  };

  const updateParam = (key: NumericGradingKey, value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectTyndallStyle = (styleId: TyndallStyle) => {
    const meta = TYNDALL_STYLES.find((s) => s.id === styleId);
    if (!meta) return;
    setShowLightHandle(true);
    setParams((prev) => ({
      ...prev,
      sunStyle: styleId,
      ...meta.defaults,
    }));
  };

  const handleExport = () => {
    if (!rendererRef.current || !scene) return;
    const dataUrl = rendererRef.current.exportFullResDataUrl(params);
    rendererRef.current.render(params, { splitPos, compareMode, inspectMode });

    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `AquaStrobe_${scene.jobId}_${activePresetId}.png`;
    a.click();
  };

  const renderSlider = (
    label: string,
    key: NumericGradingKey,
    min: number,
    max: number,
    step = 0.01,
    unit = ''
  ) => (
    <div className="slider-row" key={key}>
      <div className="slider-label-line">
        <span>{label}</span>
        <span className="slider-val">
          {params[key] > 0 && min < 0 ? '+' : ''}
          {params[key].toFixed(2)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={params[key]}
        onChange={(e) => updateParam(key, parseFloat(e.target.value))}
      />
    </div>
  );

  const leftLabel =
    inspectMode !== 'none'
      ? 'AI 蒙版透视模式 (按 O 退出)'
      : holdingOriginal
      ? '水下未调色原片 (松开空格恢复)'
      : compareMode === 0
      ? '水下原片 (RAW Input)'
      : compareMode === 1
      ? 'AI 虚拟布光结果 (AquaStrobe)'
      : 'AI 虚拟布光全屏预览';

  const rightLabel =
    inspectMode !== 'none' || compareMode === 2 || holdingOriginal
      ? null
      : compareMode === 0
      ? 'AI 虚拟布光结果 (AquaStrobe)'
      : '摄影师手工精修参考 (Reference)';

  const suitPct = scene?.diagnostics.coverage.suit_pct ?? scene?.diagnostics.coverage.wetsuit_pct ?? 0;
  const marinePct = scene?.diagnostics.coverage.marine_pct ?? 0;

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">
            <Zap size={17} />
          </div>
          <div>
            <span className="brand-title">AquaStrobe AI</span>
            <span className="brand-sub">五层语义识别 · 人物/任意色潜服/海洋生物/珊瑚礁独立布光</span>
          </div>
        </div>

        <div className="topbar-actions">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*,.orf,.arw,.cr2,.cr3,.dng,.nef,.rw2"
            style={{ display: 'none' }}
            onChange={handleUploadFile}
          />
          <button className="btn" onClick={() => fileInputRef.current?.click()}>
            <Upload size={14} />
            导入试片 (支持 JPG / 相机 RAW)
          </button>
          <button className="btn" onClick={() => handleApplyPreset(activePresetId)}>
            <RotateCcw size={14} />
            重置当前配方
          </button>
          <button className="btn btn-primary" onClick={handleExport}>
            <Download size={14} />
            导出无损成片
          </button>
        </div>
      </header>

      <div className="workspace">
        <div className="viewport-col">
          <div className="viewport-toolbar">
            <div className="pill-group">
              <button
                className={`pill-btn ${compareMode === 0 && inspectMode === 'none' ? 'active' : ''}`}
                onClick={() => {
                  setInspectMode('none');
                  setCompareMode(0);
                }}
              >
                原片 vs AI 布光
              </button>
              {scene?.referenceUrl && (
                <button
                  className={`pill-btn ${compareMode === 1 && inspectMode === 'none' ? 'active' : ''}`}
                  onClick={() => {
                    setInspectMode('none');
                    setCompareMode(1);
                  }}
                >
                  AI 布光 vs 手工精修样片
                </button>
              )}
              <button
                className={`pill-btn ${compareMode === 2 && inspectMode === 'none' ? 'active' : ''}`}
                onClick={() => {
                  setInspectMode('none');
                  setCompareMode(2);
                }}
              >
                单图成片
              </button>
            </div>

            <div className="pill-group">
              <button
                className="pill-btn"
                title="缩小 (-)"
                onClick={() => {
                  const next = Math.max(0.5, +(zoom / 1.25).toFixed(3));
                  setZoom(next);
                  if (next <= 1.0) setPan({ x: 0, y: 0 });
                }}
              >
                <ZoomOut size={13} />
              </button>
              <button
                className={`pill-btn ${Math.abs(zoom - 1.0) > 0.02 ? 'active' : ''}`}
                title="点击复位适应窗口 (快捷键 0)"
                style={{ minWidth: 48, justifyContent: 'center', fontVariantNumeric: 'tabular-nums' }}
                onClick={() => {
                  setZoom(1.0);
                  setPan({ x: 0, y: 0 });
                }}
              >
                {Math.round(zoom * 100)}%
              </button>
              <button
                className="pill-btn"
                title="放大 (+)"
                onClick={() => setZoom((z) => Math.min(5.0, +(z * 1.25).toFixed(3)))}
              >
                <ZoomIn size={13} />
              </button>
            </div>

            <div className="pill-group">
              <span style={{ fontSize: 11, color: '#64748b', padding: '0 6px', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Layers size={12} /> 蒙版检查 (O):
              </span>
              {(
                [
                  ['none', '关闭'],
                  ['composite', '五层总览'],
                  ['skin', '裸露皮肤'],
                  ['suit', '潜服/潜具'],
                  ['marine', '海洋生物'],
                  ['reef', '珊瑚礁/地形'],
                  ['depth', '3D 衰减景深'],
                ] as [MaskInspectMode, string][]
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  className={`pill-btn ${inspectMode === mode && mode !== 'none' ? 'active-amber' : inspectMode === mode ? 'active' : ''}`}
                  onClick={() => setInspectMode(mode)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div
            className={`canvas-stage ${isPanning ? 'panning' : ''}`}
            ref={stageRef}
            onDoubleClick={(e) => {
              if ((e.target as HTMLElement).closest('.light-origin-handle')) return;
              if (zoom > 1.05) {
                setZoom(1.0);
                setPan({ x: 0, y: 0 });
              } else {
                const rect = stageRef.current?.getBoundingClientRect();
                if (rect) {
                  const cx = e.clientX - (rect.left + rect.width * 0.5);
                  const cy = e.clientY - (rect.top + rect.height * 0.5);
                  setZoom(2.0);
                  setPan({ x: -cx, y: -cy });
                } else {
                  setZoom(2.0);
                }
              }
            }}
            onMouseDown={(e) => {
              // Middle-click or Option/Alt+left-click pans when zoomed; or left-click directly in single/inspect mode
              const canLeftPan = zoom > 1.02 && (inspectMode !== 'none' || compareMode === 2);
              if (e.button === 1 || (e.button === 0 && (e.altKey || canLeftPan))) {
                e.preventDefault();
                setIsPanning(true);
                panStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
              }
            }}
          >
            {loadingText && (
              <div className="loading-overlay">
                <div className="spinner" />
                <div style={{ fontSize: 13.5, color: '#e2e8f0' }}>{loadingText}</div>
              </div>
            )}

            {errorMsg && (
              <div
                style={{
                  position: 'absolute',
                  top: 18,
                  background: 'rgba(185, 28, 28, 0.9)',
                  padding: '8px 16px',
                  borderRadius: 8,
                  fontSize: 12.5,
                  zIndex: 25,
                }}
              >
                {errorMsg}
              </div>
            )}

            <div
              className="canvas-outer"
              style={
                canvasBox
                  ? {
                      width: canvasBox.width,
                      height: canvasBox.height,
                      transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                    }
                  : undefined
              }
            >
              <div
                ref={wrapperRef}
                className="canvas-wrapper"
                onMouseDown={(e) => {
                  if (e.altKey || e.button === 1) return;
                  if (inspectMode === 'none' && compareMode !== 2) {
                    setIsDraggingSplit(true);
                    updateSplitFromClientX(e.clientX);
                  }
                }}
              >
                <canvas ref={canvasRef} className="webgl-canvas" />

                <div className="corner-tag left">{leftLabel}</div>
                {rightLabel && <div className="corner-tag right">{rightLabel}</div>}

                {inspectMode === 'none' && compareMode !== 2 && !holdingOriginal && (
                  <div
                    className="split-divider"
                    style={{ left: `${splitPos * 100}%`, transform: `translateX(-1px) scaleX(${1 / zoom})` }}
                  >
                    <div
                      className="split-knob"
                      style={{ transform: `translate(-50%, -50%) scaleY(${1 / zoom})` }}
                    >
                      ◄►
                    </div>
                  </div>
                )}
              </div>

              {inspectMode === 'none' && !holdingOriginal && showLightHandle && params.sunbeams > 0.04 && (
                <div
                  className={`light-origin-handle ${isDraggingLight ? 'dragging' : ''}`}
                  style={{
                    left: `${params.sunOriginX * 100}%`,
                    top: `${params.sunOriginY * 100}%`,
                    transform: `translate(-50%, -50%) scale(${1 / zoom})`,
                  }}
                  title="拖拽移动光源起点（支持拖出画布之外）"
                  onMouseDown={(e) => {
                    e.stopPropagation();
                    setIsDraggingLight(true);
                    updateLightFromClientPos(e.clientX, e.clientY);
                  }}
                >
                  <div className="light-origin-core" />
                </div>
              )}
            </div>
          </div>

          {scene && (
            <div className="diagnostics-bar">
              <div className="diag-items">
                {scene.diagnostics.detected_summary && (
                  <span className="diag-chip">
                    <Compass size={13} color="#38bdf8" />
                    识别结果: <strong style={{ color: '#e2e8f0' }}>{scene.diagnostics.detected_summary}</strong>
                  </span>
                )}
                <span className="diag-chip">
                  水深 <strong style={{ color: '#38bdf8' }}>~{scene.diagnostics.estimated_depth_m}m</strong>
                  (红衰 {scene.diagnostics.red_loss_pct}%)
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#fb7185' }} />
                  皮肤 {scene.diagnostics.coverage.skin_pct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#c084fc' }} />
                  潜服/潜具 {suitPct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#22d3ee' }} />
                  海洋生物 {marinePct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#34d399' }} />
                  礁石 {scene.diagnostics.coverage.reef_pct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#3b82f6' }} />
                  水体 {scene.diagnostics.coverage.water_pct}%
                </span>
              </div>
              <div>
                推理耗时 {scene.diagnostics.inference_ms}ms ({scene.diagnostics.device})
              </div>
            </div>
          )}
        </div>

        <aside className="sidebar">
          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Sparkles size={14} color="#38bdf8" />
                海域布光配方 (一键预设)
              </div>
            </div>
            <div className="preset-grid">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  className={`preset-card ${activePresetId === p.id ? 'active' : ''}`}
                  onClick={() => handleApplyPreset(p.id)}
                >
                  <span className="preset-badge">{p.badge}</span>
                  <div className="preset-name">{p.name}</div>
                  <div className="preset-desc">{p.subtitle}</div>
                </button>
              ))}
            </div>
            <div style={{ marginTop: 10 }}>
              <div className="slider-label-line" style={{ marginBottom: 6 }}>
                <span>视觉主角焦点 (最亮主体)</span>
                <span className="slider-val">
                  {params.heroFocus === 'auto'
                    ? `自动 (${scene?.diagnostics.hero_subject === 'diver' ? '潜水员' : scene?.diagnostics.hero_subject === 'marine' ? '海洋生物' : scene?.diagnostics.hero_subject === 'reef' ? '珊瑚礁' : '均衡'})`
                    : params.heroFocus === 'diver'
                    ? '突出潜水员'
                    : params.heroFocus === 'marine'
                    ? '突出海洋生物'
                    : '突出珊瑚礁'}
                </span>
              </div>
              <div className="pill-group" style={{ width: '100%', justifyContent: 'space-between' }}>
                {(
                  [
                    ['auto', '自动'],
                    ['diver', '潜水员'],
                    ['marine', '海洋生物'],
                    ['reef', '珊瑚礁'],
                  ] as [HeroFocus, string][]
                ).map(([hf, label]) => (
                  <button
                    key={hf}
                    className={`pill-btn ${params.heroFocus === hf ? 'active' : ''}`}
                    style={{ flex: 1, justifyContent: 'center', fontSize: 11, padding: '4px 4px' }}
                    onClick={() => setParams((prev) => ({ ...prev, heroFocus: hf }))}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Zap size={14} color="#f59e0b" />
                人物主灯：裸露皮肤与潜服潜具
              </div>
              <button
                className="pill-btn"
                style={{ fontSize: 11, padding: '2px 7px' }}
                onClick={() => setInspectMode(inspectMode === 'skin' ? 'suit' : inspectMode === 'suit' ? 'none' : 'skin')}
              >
                <Eye size={11} /> 查皮肤/潜服
              </button>
            </div>
            {renderSlider('裸露皮肤补光 (Skin Strobe)', 'skinStrobe', 0, 1.4)}
            {renderSlider('肤色色温：白皙 ↔ 古铜', 'skinWarmth', 0, 1.4)}
            {renderSlider('皮肤光影立体反差', 'skinContrast', 0, 1.4)}
            {renderSlider('潜服/脚蹼去水色原色还原', 'suitRestore', 0, 1.4)}
          </div>

          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Fish size={14} color="#22d3ee" />
                海洋生物与珊瑚礁辅灯
              </div>
              <button
                className="pill-btn"
                style={{ fontSize: 11, padding: '2px 7px' }}
                onClick={() => setInspectMode(inspectMode === 'marine' ? 'none' : 'marine')}
              >
                <Eye size={11} /> 看海洋生物
              </button>
            </div>
            {renderSlider('海洋生物清透还原 (鲸/鲨/龟/鱼)', 'marineClarity', 0, 1.4)}
            {renderSlider('银鳞金属反光 (杰克鱼/沙丁鱼)', 'marineSilver', 0, 1.4)}
            {renderSlider('前景礁石去青绿偏色', 'reefNeutralize', 0, 1.3)}
            {renderSlider('岩石冷灰 (-) ↔ 珊瑚鲜艳 (+)', 'reefVibrance', -0.45, 1.4)}
            {renderSlider('生物与岩石表面微反差', 'rockClarity', 0, 1.4)}
            {renderSlider('闪光距离衰减率 (Falloff)', 'depthFalloff', 0.25, 2.4)}
          </div>

          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Waves size={14} color="#38bdf8" />
                相机快门：背景海水与净水
              </div>
            </div>
            {renderSlider('环境光快门压暗 (EV)', 'ambientEv', -1.8, 0.4, 0.01, ' EV')}
            {renderSlider('海水色相：浅青 ↔ 深海蓝', 'oceanHue', 0, 1.3)}
            {renderSlider('深渊暗部纵向渐晕', 'abyssalGradient', 0, 1.3)}
            {renderSlider('净水度 (消除背散射灰雾)', 'dehaze', 0, 1.3)}
          </div>

          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Sun size={14} color="#fcd34d" />
                水下天光：五种风格丁达尔光束
              </div>
              <button
                className={`pill-btn ${showLightHandle ? 'active' : ''}`}
                style={{ fontSize: 11, padding: '2px 7px' }}
                onClick={() => setShowLightHandle((v) => !v)}
                title="在画布上显示/隐藏可拖拽的光源定位点"
              >
                <Crosshair size={11} /> {showLightHandle ? '光源锚点' : '显示锚点'}
              </button>
            </div>
            <div className="tyndall-grid">
              {TYNDALL_STYLES.map((st) => (
                <button
                  key={st.id}
                  className={`tyndall-chip ${params.sunStyle === st.id ? 'active' : ''}`}
                  onClick={() => handleSelectTyndallStyle(st.id)}
                  title={st.desc}
                >
                  <span className="tyndall-chip-name">{st.name}</span>
                  <span className="tyndall-chip-tag">{st.tag}</span>
                </button>
              ))}
            </div>
            <div className="tyndall-hint">
              提示：光源圆点可自由拖到画布内外任意位置（如上方水面或侧方画外）
            </div>
            {renderSlider('光束强度 (Intensity)', 'sunbeams', 0, 1.45)}
            {renderSlider('光束方向 / 角度', 'sunAngle', -0.95, 0.95)}
            {renderSlider('光束扩散 / 覆盖范围', 'sunSpread', 0.15, 1.45)}
            {renderSlider('光色冷暖：深海蓝 ↔ 暖金', 'sunWarmth', 0, 1.0)}
          </div>
        </aside>
      </div>
    </div>
  );
}
