import { GradingParams } from './presets';

export type MaskInspectMode =
  | 'none'
  | 'composite'
  | 'skin'
  | 'wetsuit'
  | 'reef'
  | 'depth';

const VERTEX_SHADER = `#version 300 es
precision highp float;
in vec2 a_pos;
out vec2 v_uv;

void main() {
  v_uv = a_pos * 0.5 + 0.5;
  // Flip Y so texture top is screen top
  v_uv.y = 1.0 - v_uv.y;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_rawTex;
uniform sampler2D u_maskTex;
uniform sampler2D u_refTex;
uniform int u_hasRef;

uniform vec2 u_texelSize;
uniform float u_splitPos;       // 0..1 split curtain position
uniform int u_compareMode;      // 0: Raw vs AI, 1: AI vs Reference, 2: Full AI only
uniform int u_inspectMode;      // 0: none, 1: composite, 2: skin, 3: wetsuit, 4: reef, 5: depth

// Grading parameters
uniform float u_skinStrobe;
uniform float u_skinWarmth;
uniform float u_skinContrast;
uniform float u_wetsuitCrush;

uniform float u_reefNeutralize;
uniform float u_reefVibrance;
uniform float u_rockClarity;
uniform float u_depthFalloff;

uniform float u_ambientEv;
uniform float u_oceanHue;
uniform float u_abyssalGradient;
uniform float u_dehaze;

uniform float u_sunbeams;
uniform float u_sunAngle;

// Smooth procedural noise for volumetric sunbeams
float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

float valueNoise(float x) {
  float i = floor(x);
  float f = fract(x);
  float u = f * f * (3.0 - 2.0 * f);
  return mix(hash11(i), hash11(i + 1.0), u);
}

float sunShaftPattern(vec2 uv, float angle) {
  vec2 rayCoord = vec2(uv.x + uv.y * angle, uv.y);
  float n = 0.0;
  n += 0.50 * valueNoise(rayCoord.x * 9.0 + 1.7);
  n += 0.30 * valueNoise(rayCoord.x * 21.0 - 4.3);
  n += 0.20 * valueNoise(rayCoord.x * 43.0 + 8.1);
  // Sharpen into distinct Tyndall light shafts
  float shafts = pow(clamp(n, 0.0, 1.0), 2.8);
  // Fade gracefully with depth
  float depthFade = exp(-uv.y * 2.1) * smoothstep(0.98, 0.05, uv.y);
  return shafts * depthFade;
}

// Compute real physical occlusion from cliff/diver masks toward water surface!
float computeSunOcclusion(vec2 uv, float angle) {
  float occ = 1.0;
  const int STEPS = 10;
  for (int i = 1; i <= STEPS; i++) {
    float t = float(i) / float(STEPS);
    float dy = uv.y * t * 0.65;
    vec2 sampleUv = uv + vec2(dy * angle, -dy);
    if (sampleUv.y < 0.0 || sampleUv.x < 0.0 || sampleUv.x > 1.0) break;
    vec4 m = texture(u_maskTex, sampleUv);
    float solidBlocker = clamp(m.r + m.g + m.b * 0.85, 0.0, 1.0);
    occ *= (1.0 - 0.11 * solidBlocker);
  }
  return clamp(occ, 0.18, 1.0);
}

// Local structure detail for crisp rock/skin texture without haloing
float sampleLuminance(vec2 uv) {
  vec3 c = texture(u_rawTex, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
  return 0.18 * c.r + 0.54 * c.g + 0.28 * c.b;
}

vec3 gradePixel(vec2 uv) {
  vec3 raw = texture(u_rawTex, uv).rgb;
  vec4 masks = texture(u_maskTex, uv);

  float skinMask = masks.r;
  float suitMask = masks.g;
  float reefMask = masks.b;
  float depthProx = masks.a; // 1.0 = closest to strobe, 0.0 = far open ocean
  float waterMask = clamp(1.0 - skinMask - suitMask - reefMask, 0.0, 1.0);

  // Local micro-contrast detail from 4-tap neighborhood (~3px radius)
  vec2 off = u_texelSize * 2.5;
  float lumCenter = 0.18 * raw.r + 0.54 * raw.g + 0.28 * raw.b;
  float lumBlur = 0.25 * (
    sampleLuminance(uv + vec2(off.x, 0.0)) +
    sampleLuminance(uv - vec2(off.x, 0.0)) +
    sampleLuminance(uv + vec2(0.0, off.y)) +
    sampleLuminance(uv - vec2(0.0, off.y))
  );
  float highFreqDetail = lumCenter - lumBlur;

  // =========================================================================
  // 1. AMBIENT WATER LAYER (快门控制环境光 + 去散射灰雾 + 深海蓝偏移)
  // =========================================================================
  vec3 water = raw;
  // Backscatter veil subtraction (removes milky cyan haze)
  vec3 veil = vec3(0.015, 0.095, 0.105) * u_dehaze * 0.75;
  water = max(vec3(0.0), (water - veil) / max(vec3(0.2), 1.0 - veil));
  water = pow(clamp(water, 0.0, 1.0), vec3(1.0 + 0.28 * u_dehaze));

  // Shift cyan-green water toward rich sapphire / abyssal navy blue without purple cast
  float targetGreen = mix(water.g, water.b * 0.74, clamp(u_oceanHue * 0.72, 0.0, 1.0));
  float targetRed = water.r * mix(1.0, 0.68, clamp(u_oceanHue * 0.65, 0.0, 1.0));
  float targetBlue = water.b * mix(1.0, 1.04, clamp(u_oceanHue * 0.5, 0.0, 1.0));
  water = vec3(targetRed, targetGreen, targetBlue);

  // Shutter speed exposure pull-down + abyssal vertical depth gradient
  float shutterGain = exp2(u_ambientEv);
  float verticalDepth = mix(1.0, mix(0.96, 0.30, smoothstep(0.05, 0.98, uv.y)), clamp(u_abyssalGradient, 0.0, 1.4));
  // Subtle extra contrast in deep water shadows
  water = water * shutterGain * verticalDepth;
  water = mix(water, pow(max(water, vec3(0.0)), vec3(1.16)) * 1.08, clamp(u_abyssalGradient * 0.5, 0.0, 0.75));

  // =========================================================================
  // 2. BARE SKIN LAYER (虚拟主灯：基于高信噪比 G/B 明度重建全光谱古铜肤色)
  // =========================================================================
  float cleanSkinLum = max(0.0, lumCenter - 0.14 * u_dehaze) / max(0.3, 1.0 - 0.14 * u_dehaze);
  // Sculpting S-curve: rich midtone/shadow modeling while preserving wet sunlit highlights
  float sculptedLum = pow(clamp(cleanSkinLum, 0.0, 1.0), 1.28 + 0.52 * u_skinContrast);
  sculptedLum = clamp(sculptedLum * 0.78 + 0.22 * smoothstep(0.22, 0.92, cleanSkinLum), 0.0, 1.0);
  sculptedLum = clamp(sculptedLum + highFreqDetail * (0.45 + 0.35 * u_skinContrast), 0.0, 1.0);

  // Subtle organic flush from residual red channel where available
  float residualWarmth = clamp((raw.r / max(lumCenter, 0.08)) - 0.22, -0.08, 0.25);

  // Chromaticity ramp: shadows have deeper warm umber, highlights have softer sunlit ivory-bronze
  vec3 fairTone = vec3(1.14, 0.93, 0.85);
  vec3 shadowBronze = vec3(1.30, 0.86, 0.73);
  vec3 highlightBronze = vec3(1.16, 0.95, 0.87);
  vec3 bronzeTone = mix(shadowBronze, highlightBronze, smoothstep(0.25, 0.75, sculptedLum));
  vec3 skinTint = mix(fairTone, bronzeTone, clamp(u_skinWarmth * 0.85, 0.0, 1.25));
  skinTint.r += residualWarmth * 0.22;

  // Apply realistic 5500K strobe exposure level matched to scene mood
  float skinExposure = mix(0.68, 0.56, clamp(-u_ambientEv * 0.5, 0.0, 1.0));
  vec3 strobeSkin = sculptedLum * skinTint * skinExposure * (0.55 + 0.45 * u_skinStrobe);
  // Blend gently with ambient water lighting when skinStrobe < 1
  vec3 skinFinal = mix(water, strobeSkin, clamp(u_skinStrobe, 0.0, 1.0));

  // =========================================================================
  // 3. WETSUIT / DARK GEAR LAYER (潜水服去青雾压实黑位，保留湿润边缘反光)
  // =========================================================================
  float suitLum = max(0.0, lumCenter - 0.18 * u_dehaze) / max(0.3, 1.0 - 0.18 * u_dehaze);
  float crushedSuitLum = pow(clamp(suitLum, 0.0, 1.0), 1.55 + 0.75 * u_wetsuitCrush) * mix(0.68, 0.34, clamp(u_wetsuitCrush, 0.0, 1.2));
  crushedSuitLum = max(0.012, crushedSuitLum + highFreqDetail * 0.35);
  // Subtle cool ocean rim reflection on wet black neoprene
  vec3 suitCoolBlack = crushedSuitLum * vec3(0.58, 0.86, 1.12);
  vec3 suitFinal = mix(water, suitCoolBlack, clamp(u_wetsuitCrush, 0.0, 1.0));

  // =========================================================================
  // 4. REEF / CLIFF / CORAL LAYER (广角辅灯 + 逆平方距离衰减 Falloff)
  // =========================================================================
  // Physical inverse-square / exponential attenuation with distance from camera!
  float nearWeight = pow(clamp(depthProx * 1.12, 0.0, 1.0), u_depthFalloff);

  float rockLum = max(0.0, lumCenter - 0.15 * u_dehaze) / max(0.3, 1.0 - 0.15 * u_dehaze);
  rockLum = pow(clamp(rockLum, 0.0, 1.0), 1.38 + 0.25 * u_dehaze);
  // Inject crisp limestone/coral micro-contrast clarity
  rockLum = clamp(rockLum + highFreqDetail * (1.25 * u_rockClarity), 0.0, 1.0);

  float rockExposure = mix(0.66, 0.44, clamp(-u_ambientEv * 0.55, 0.0, 1.0));
  // Neutral stone base (eliminates green/cyan algae cast completely)
  vec3 neutralStone = rockLum * rockExposure * vec3(0.84, 0.96, 1.05);

  // Extract latent coral/mineral chrominance for True Reef ecological mode
  vec3 normChroma = raw / max(lumCenter, 0.06);
  // Compensate underwater red/warm attenuation on close coral structures
  vec3 coralRestored = rockLum * rockExposure * vec3(
    clamp(normChroma.r * 2.65 + 0.32, 0.4, 1.65),
    clamp(normChroma.g * 0.92, 0.4, 1.25),
    clamp(normChroma.b * 0.84, 0.4, 1.20)
  );

  vec3 litReef;
  if (u_reefVibrance >= 0.0) {
    litReef = mix(neutralStone, coralRestored, clamp(u_reefVibrance, 0.0, 1.35));
  } else {
    // Moody desaturated slate/volcanic stone for freediving cinema look
    float gray = dot(neutralStone, vec3(0.299, 0.587, 0.114));
    vec3 moodySlate = mix(neutralStone, vec3(gray) * vec3(0.88, 0.98, 1.08), clamp(-u_reefVibrance * 1.4, 0.0, 0.85));
    litReef = moodySlate;
  }

  // Deep reefs smoothly inherit ambient deep-sea blue according to depthFalloff!
  vec3 deepAmbientRock = mix(water * 0.88, neutralStone * vec3(0.62, 0.90, 1.18), 0.48);
  vec3 reefTarget = mix(deepAmbientRock, litReef, clamp(nearWeight * 0.72 + 0.28, 0.0, 1.0));
  vec3 reefFinal = mix(water, reefTarget, clamp(u_reefNeutralize, 0.0, 1.0));

  // =========================================================================
  // 5. COMPOSITE ALL SEMANTIC LAYERS + VOLUMETRIC GOD RAYS
  // =========================================================================
  vec3 composite =
    water * waterMask +
    reefFinal * reefMask +
    suitFinal * suitMask +
    skinFinal * skinMask;

  // Volumetric Tyndall Sunbeams from ocean surface with physical cliff/diver shadow occlusion
  if (u_sunbeams > 0.01) {
    float shafts = sunShaftPattern(uv, u_sunAngle);
    float occ = computeSunOcclusion(uv, u_sunAngle);
    vec3 beamColor = mix(vec3(0.18, 0.62, 0.78), vec3(0.12, 0.48, 0.68), clamp(u_oceanHue, 0.0, 1.0));
    composite += beamColor * shafts * occ * u_sunbeams * 0.55;
  }

  // Gentle filmic highlight roll-off so highlights never clip harshly
  composite = composite / (1.0 + 0.12 * composite);
  return clamp(composite, 0.0, 1.0);
}

vec3 renderInspectOverlay(vec2 uv, vec3 graded) {
  vec3 raw = texture(u_rawTex, uv).rgb;
  vec4 m = texture(u_maskTex, uv);
  vec3 base = raw * 0.28;

  if (u_inspectMode == 1) {
    // 4-Layer Semantic Composite Overlay
    float water = clamp(1.0 - m.r - m.g - m.b, 0.0, 1.0);
    return clamp(
      base +
      m.r * vec3(1.00, 0.42, 0.22) * 0.82 +  // Coral-Orange = Bare Skin
      m.g * vec3(0.78, 0.30, 1.00) * 0.80 +  // Violet = Wetsuit / Gear
      m.b * vec3(0.20, 0.88, 0.52) * 0.75 +  // Emerald = Reef / Cliff
      water * vec3(0.08, 0.45, 0.92) * 0.45, // Ocean Blue = Open Water
      0.0, 1.0
    );
  }
  if (u_inspectMode == 2) {
    // Lightroom-style Red Rubylith Mask for Skin
    return mix( vec3(dot(raw, vec3(0.299, 0.587, 0.114))) * 0.45, vec3(1.0, 0.35, 0.18), m.r );
  }
  if (u_inspectMode == 3) {
    // Wetsuit / Dark Gear Mask
    return mix( vec3(dot(raw, vec3(0.299, 0.587, 0.114))) * 0.45, vec3(0.75, 0.28, 1.0), m.g );
  }
  if (u_inspectMode == 4) {
    // Reef / Cliff Foreground Mask
    return mix( vec3(dot(raw, vec3(0.299, 0.587, 0.114))) * 0.45, vec3(0.18, 0.90, 0.52), m.b );
  }
  if (u_inspectMode == 5) {
    // 3D Proximity / Strobe Falloff Heatmap (Turbo/Inferno-inspired)
    float d = m.a;
    vec3 cold = vec3(0.06, 0.10, 0.32);
    vec3 mid = vec3(0.12, 0.62, 0.72);
    vec3 warm = vec3(0.98, 0.76, 0.20);
    vec3 hot = vec3(1.00, 0.30, 0.18);
    if (d < 0.45) return mix(cold, mid, d / 0.45);
    if (d < 0.78) return mix(mid, warm, (d - 0.45) / 0.33);
    return mix(warm, hot, (d - 0.78) / 0.22);
  }
  return graded;
}

void main() {
  vec3 aiGraded = gradePixel(v_uv);

  if (u_inspectMode != 0) {
    outColor = vec4(renderInspectOverlay(v_uv, aiGraded), 1.0);
    return;
  }

  if (u_compareMode == 2) {
    outColor = vec4(aiGraded, 1.0);
    return;
  }

  if (u_compareMode == 0) {
    // Left = Original Raw, Right = AI Virtual Strobe
    vec3 raw = texture(u_rawTex, v_uv).rgb;
    vec3 col = v_uv.x < u_splitPos ? raw : aiGraded;
    outColor = vec4(col, 1.0);
    return;
  }

  // u_compareMode == 1: Left = AI Virtual Strobe, Right = Photographer Manual Reference
  if (u_hasRef == 1) {
    vec3 ref = texture(u_refTex, v_uv).rgb;
    vec3 col = v_uv.x < u_splitPos ? aiGraded : ref;
    outColor = vec4(col, 1.0);
  } else {
    outColor = vec4(aiGraded, 1.0);
  }
}
`;

export class UnderwaterWebGLRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private program: WebGLProgram;
  private rawTex: WebGLTexture | null = null;
  private maskTex: WebGLTexture | null = null;
  private refTex: WebGLTexture | null = null;
  private hasRef = false;
  private imgWidth = 1;
  private imgHeight = 1;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false });
    if (!gl) {
      throw new Error('当前浏览器不支持 WebGL2');
    }
    this.gl = gl;
    this.program = this.createProgram(VERTEX_SHADER, FRAGMENT_SHADER);
    this.initQuad();
  }

  private compileShader(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader 编译失败: ${info}`);
    }
    return shader;
  }

  private createProgram(vsSource: string, fsSource: string): WebGLProgram {
    const gl = this.gl;
    const vs = this.compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Shader Program 链接失败: ${gl.getProgramInfoLog(prog)}`);
    }
    return prog;
  }

  private initQuad(): void {
    const gl = this.gl;
    const vertices = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(this.program, 'a_pos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  }

  private createTextureFromImage(img: HTMLImageElement): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    return tex;
  }

  private loadImage(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`加载图像失败: ${url}`));
      img.src = url;
    });
  }

  async loadScene(rawUrl: string, maskUrl: string, refUrl?: string | null): Promise<{ width: number; height: number }> {
    const gl = this.gl;
    const [rawImg, maskImg, refImg] = await Promise.all([
      this.loadImage(rawUrl),
      this.loadImage(maskUrl),
      refUrl ? this.loadImage(refUrl) : Promise.resolve(null),
    ]);

    if (this.rawTex) gl.deleteTexture(this.rawTex);
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    if (this.refTex) gl.deleteTexture(this.refTex);

    this.imgWidth = rawImg.naturalWidth;
    this.imgHeight = rawImg.naturalHeight;
    this.canvas.width = this.imgWidth;
    this.canvas.height = this.imgHeight;

    this.rawTex = this.createTextureFromImage(rawImg);
    this.maskTex = this.createTextureFromImage(maskImg);
    if (refImg) {
      this.refTex = this.createTextureFromImage(refImg);
      this.hasRef = true;
    } else {
      this.refTex = this.createTextureFromImage(rawImg);
      this.hasRef = false;
    }

    return { width: this.imgWidth, height: this.imgHeight };
  }

  render(
    params: GradingParams,
    options: {
      splitPos: number;
      compareMode: 0 | 1 | 2;
      inspectMode: MaskInspectMode;
    }
  ): void {
    const gl = this.gl;
    if (!this.rawTex || !this.maskTex || !this.refTex) return;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.program);

    const set1f = (name: string, val: number) => gl.uniform1f(gl.getUniformLocation(this.program, name), val);
    const set1i = (name: string, val: number) => gl.uniform1i(gl.getUniformLocation(this.program, name), val);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rawTex);
    set1i('u_rawTex', 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
    set1i('u_maskTex', 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.refTex);
    set1i('u_refTex', 2);

    set1i('u_hasRef', this.hasRef ? 1 : 0);
    gl.uniform2f(gl.getUniformLocation(this.program, 'u_texelSize'), 1.0 / this.imgWidth, 1.0 / this.imgHeight);
    set1f('u_splitPos', options.splitPos);
    set1i('u_compareMode', options.compareMode);

    const inspectMap: Record<MaskInspectMode, number> = {
      none: 0,
      composite: 1,
      skin: 2,
      wetsuit: 3,
      reef: 4,
      depth: 5,
    };
    set1i('u_inspectMode', inspectMap[options.inspectMode]);

    set1f('u_skinStrobe', params.skinStrobe);
    set1f('u_skinWarmth', params.skinWarmth);
    set1f('u_skinContrast', params.skinContrast);
    set1f('u_wetsuitCrush', params.wetsuitCrush);

    set1f('u_reefNeutralize', params.reefNeutralize);
    set1f('u_reefVibrance', params.reefVibrance);
    set1f('u_rockClarity', params.rockClarity);
    set1f('u_depthFalloff', params.depthFalloff);

    set1f('u_ambientEv', params.ambientEv);
    set1f('u_oceanHue', params.oceanHue);
    set1f('u_abyssalGradient', params.abyssalGradient);
    set1f('u_dehaze', params.dehaze);

    set1f('u_sunbeams', params.sunbeams);
    set1f('u_sunAngle', params.sunAngle);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  exportFullResDataUrl(params: GradingParams): string {
    this.render(params, { splitPos: 0, compareMode: 2, inspectMode: 'none' });
    return this.canvas.toDataURL('image/png');
  }
}
