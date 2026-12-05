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
} from 'lucide-react';
import { GradingParams, PRESETS } from './presets';
import { MaskInspectMode, UnderwaterWebGLRenderer } from './webglRenderer';

interface Diagnostics {
  width: number;
  height: number;
  inference_ms: number;
  device: string;
  estimated_depth_m: number;
  red_loss_pct: number;
  water_type: string;
  water_rgb: number[];
  coverage: {
    skin_pct: number;
    wetsuit_pct: number;
    reef_pct: number;
    water_pct: number;
  };
}

interface AnalyzeResponse {
  jobId: string;
  title: string;
  rawUrl: string;
  maskUrl: string;
  referenceUrl: string | null;
  diagnostics: Diagnostics;
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<UnderwaterWebGLRenderer | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [scene, setScene] = useState<AnalyzeResponse | null>(null);
  const [loadingText, setLoadingText] = useState<string | null>('正在启动 AI 水下视觉引擎并加载样片...');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [activePresetId, setActivePresetId] = useState<string>(PRESETS[0].id);
  const [params, setParams] = useState<GradingParams>({ ...PRESETS[0].params });

  // 0: Raw vs AI, 1: AI vs Photographer Reference, 2: Full AI
  const [compareMode, setCompareMode] = useState<0 | 1 | 2>(0);
  const [splitPos, setSplitPos] = useState<number>(0.22);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [inspectMode, setInspectMode] = useState<MaskInspectMode>('none');
  const [holdingOriginal, setHoldingOriginal] = useState<boolean>(false);

  // Initialize WebGL2 Renderer & fetch built-in sample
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
        setLoadingText('AI 正在识别人物皮肤、潜服、礁石与 3D 景深蒙版...');
        const resp = await fetch('/api/sample');
        if (!resp.ok) throw new Error(`后端接口返回 ${resp.status}`);
        const data: AnalyzeResponse = await resp.json();
        await rendererRef.current!.loadScene(data.rawUrl, data.maskUrl, data.referenceUrl);
        setScene(data);
        setLoadingText(null);
      } catch (err: any) {
        setErrorMsg(err.message || '加载样片失败');
        setLoadingText(null);
      }
    })();
  }, []);

  // Re-render WebGL2 at 60fps whenever sliders, split curtain, or mask view change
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

  // Keyboard shortcuts: 'O' toggles composite mask overlay (like Lightroom!), Space holds original
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === 'o' || e.key === 'O') {
        setInspectMode((prev) => (prev === 'none' ? 'composite' : 'none'));
      } else if (e.code === 'Space') {
        e.preventDefault();
        setHoldingOriginal(true);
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

  // Split curtain mouse drag handling
  const updateSplitFromClientX = useCallback((clientX: number) => {
    if (!wrapperRef.current) return;
    const rect = wrapperRef.current.getBoundingClientRect();
    const ratio = (clientX - rect.left) / Math.max(rect.width, 1);
    setSplitPos(Math.min(0.98, Math.max(0.02, ratio)));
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

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !rendererRef.current) return;
    setErrorMsg(null);
    setLoadingText(`正在解码并提取「${file.name}」的多层水下蒙版...`);

    try {
      const formData = new FormData();
      formData.append('file', file);
      const resp = await fetch('/api/analyze', { method: 'POST', body: formData });
      if (!resp.ok) throw new Error(`上传分析失败 (${resp.status})`);
      const data: AnalyzeResponse = await resp.json();
      await rendererRef.current.loadScene(data.rawUrl, data.maskUrl, data.referenceUrl);
      setScene(data);
      if (!data.referenceUrl && compareMode === 1) {
        setCompareMode(0);
      }
      setInspectMode('none');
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

  const updateParam = <K extends keyof GradingParams>(key: K, value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleExport = () => {
    if (!rendererRef.current || !scene) return;
    const dataUrl = rendererRef.current.exportFullResDataUrl(params);
    // Restore interactive view immediately after snapshot
    rendererRef.current.render(params, { splitPos, compareMode, inspectMode });

    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `AquaStrobe_${scene.jobId}_${activePresetId}.png`;
    a.click();
  };

  const renderSlider = (
    label: string,
    key: keyof GradingParams,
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

  return (
    <div className="studio-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">
            <Zap size={17} />
          </div>
          <div>
            <span className="brand-title">AquaStrobe AI</span>
            <span className="brand-sub">水下虚拟闪光灯 · 智能分区调色原型</span>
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

      {/* Main Workspace */}
      <div className="workspace">
        {/* Left Viewport Column */}
        <div className="viewport-col">
          <div className="viewport-toolbar">
            {/* Compare Mode Switcher */}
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

            {/* AI Layer Mask X-Ray Switcher */}
            <div className="pill-group">
              <span style={{ fontSize: 11, color: '#64748b', padding: '0 6px', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Layers size={12} /> 蒙版检查 (快捷键 O):
              </span>
              {(
                [
                  ['none', '关闭'],
                  ['composite', '四层总览'],
                  ['skin', '人物皮肤'],
                  ['wetsuit', '黑潜服'],
                  ['reef', '礁石前景'],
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

          {/* WebGL2 Interactive Canvas */}
          <div className="canvas-stage">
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
              ref={wrapperRef}
              className="canvas-wrapper"
              onMouseDown={(e) => {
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
                <div className="split-divider" style={{ left: `${splitPos * 100}%` }}>
                  <div className="split-knob">◄►</div>
                </div>
              )}
            </div>
          </div>

          {/* Bottom Optical Diagnostics Bar */}
          {scene && (
            <div className="diagnostics-bar">
              <div className="diag-items">
                <span className="diag-chip">
                  <Compass size={13} color="#38bdf8" />
                  水质诊断: <strong style={{ color: '#e2e8f0' }}>{scene.diagnostics.water_type}</strong>
                </span>
                <span className="diag-chip">
                  估算等效水深: <strong style={{ color: '#38bdf8' }}>~{scene.diagnostics.estimated_depth_m}m</strong>
                  (红光衰减 {scene.diagnostics.red_loss_pct}%)
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#fb7185' }} />
                  皮肤 {scene.diagnostics.coverage.skin_pct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#c084fc' }} />
                  潜服 {scene.diagnostics.coverage.wetsuit_pct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#34d399' }} />
                  礁石 {scene.diagnostics.coverage.reef_pct}%
                </span>
                <span className="diag-chip">
                  <span className="dot" style={{ background: '#38bdf8' }} />
                  水体 {scene.diagnostics.coverage.water_pct}%
                </span>
              </div>
              <div>
                推理耗时 {scene.diagnostics.inference_ms}ms ({scene.diagnostics.device}) · 按住空格对比原图
              </div>
            </div>
          )}
        </div>

        {/* Right Photographer Virtual Strobe Console */}
        <aside className="sidebar">
          {/* 1. Master Presets */}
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
          </div>

          {/* 2. Key Strobe: Subject Skin & Wetsuit */}
          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Zap size={14} color="#f59e0b" />
                虚拟主灯：人物肤色与潜服
              </div>
              <button
                className="pill-btn"
                style={{ fontSize: 11, padding: '2px 7px' }}
                onClick={() => setInspectMode(inspectMode === 'skin' ? 'none' : 'skin')}
              >
                <Eye size={11} /> 看皮肤选区
              </button>
            </div>
            {renderSlider('主灯补光强度 (Skin Strobe)', 'skinStrobe', 0, 1.4)}
            {renderSlider('肤色色温：白皙 ↔ 古铜', 'skinWarmth', 0, 1.4)}
            {renderSlider('肌肉与光影立体反差', 'skinContrast', 0, 1.4)}
            {renderSlider('黑潜服去青雾压黑', 'wetsuitCrush', 0, 1.4)}
          </div>

          {/* 3. Wide Fill Strobe: Reef & Distance Falloff */}
          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Layers size={14} color="#10b981" />
                广角辅灯：礁石与距离衰减
              </div>
              <button
                className="pill-btn"
                style={{ fontSize: 11, padding: '2px 7px' }}
                onClick={() => setInspectMode(inspectMode === 'depth' ? 'none' : 'depth')}
              >
                <Eye size={11} /> 看衰减深度
              </button>
            </div>
            {renderSlider('前景礁石去青绿偏色', 'reefNeutralize', 0, 1.3)}
            {renderSlider('岩石冷灰 (-) ↔ 珊瑚鲜艳 (+)', 'reefVibrance', -0.45, 1.4)}
            {renderSlider('岩石表面微反差清晰度', 'rockClarity', 0, 1.4)}
            {renderSlider('闪光距离衰减率 (Falloff)', 'depthFalloff', 0.25, 2.4)}
          </div>

          {/* 4. Ambient Shutter: Water & Dehaze */}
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

          {/* 5. Volumetric Sunbeams */}
          <div className="section-card">
            <div className="section-header">
              <div className="section-title">
                <Sun size={14} color="#fcd34d" />
                水下天光：体积丁达尔光束
              </div>
            </div>
            {renderSlider('水面追光光柱强度', 'sunbeams', 0, 1.4)}
            {renderSlider('天光入射角度', 'sunAngle', -0.4, 0.4)}
          </div>
        </aside>
      </div>
    </div>
  );
}
