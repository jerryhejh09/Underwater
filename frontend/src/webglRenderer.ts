import { GradingParams, HeroFocus, TyndallStyle } from './presets';

export type MaskInspectMode =
  | 'none'
  | 'composite'
  | 'skin'
  | 'suit'
  | 'marine'
  | 'reef'
  | 'depth';

const VERTEX_SHADER = `#version 300 es
precision highp float;
in vec2 a_pos;
out vec2 v_uv;

void main() {
  v_uv = a_pos * 0.5 + 0.5;
  v_uv.y = 1.0 - v_uv.y;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_rawTex;
uniform sampler2D u_maskTex;   // R=skin, G=suit/gear(any color), B=reef, A=depth
uniform sampler2D u_auxTex;    // R=marine_life(whale/shark/turtle/fish)
uniform sampler2D u_refTex;
uniform int u_hasRef;

uniform vec2 u_texelSize;
uniform vec3 u_waterRgb;        // Measured open-water ambient RGB for adaptive white-balance
uniform float u_sceneLuma;      // Measured scene average luminance (prevents crushing already-dark photos!)
uniform float u_lumaP02;        // Scene 2nd-percentile black floor for crystal auto-levels
uniform float u_lumaP98;        // Scene 98th-percentile white ceiling for crystal auto-levels
uniform float u_greenCast;      // Measured green-vs-blue water cast (>0 murky green, <0 cobalt blue)
uniform int u_heroMode;         // 0: diver is hero (brightest!), 1: marine is hero, 2: reef is hero, 3: balanced
uniform int u_marineSubtype;    // 0: general/pelagic/reef, 1: jackfish_school, 2: sardine_baitball
uniform float u_splitPos;
uniform int u_compareMode;      // 0: Raw vs AI, 1: AI vs Reference, 2: Full AI only
uniform int u_inspectMode;      // 0: none, 1: composite, 2: skin, 3: suit, 4: marine, 5: reef, 6: depth

// Grading parameters
uniform float u_skinStrobe;
uniform float u_skinWarmth;
uniform float u_skinContrast;
uniform float u_suitRestore;

uniform float u_marineClarity;
uniform float u_marineSilver;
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
uniform int u_sunStyle;         // 0: deep_soft, 1: radial_burst, 2: cenote_curtain, 3: spotlight_cone, 4: tropical_warm
uniform vec2 u_sunOrigin;       // Normalized 0..1 light origin on canvas
uniform float u_sunSpread;      // 0.15..1.5 beam spread / curtain width
uniform float u_sunWarmth;      // 0..1 color temperature (icy blue <-> golden sun)
uniform float u_aspect;         // width / height for circular radial geometry

float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float valueNoise(float x) {
  float i = floor(x);
  float f = fract(x);
  float u = f * f * (3.0 - 2.0 * f);
  return mix(hash11(i), hash11(i + 1.0), u);
}

float valueNoise2D(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Smooth 2D FBM for organic underwater volumetric scattering (no barcode artifacts)
float fbm2D(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * valueNoise2D(p);
    p = rot * p * 2.03 + vec2(3.1, 1.7);
    a *= 0.5;
  }
  return v;
}

// Seamless 360-degree angular noise on unit circle (zero seam at +/- pi)
float angularNoise(vec2 unitDir, float freq) {
  return valueNoise2D(unitDir * freq + vec2(7.3, 13.1));
}

float sampleLuminance(vec2 uv) {
  vec3 c = texture(u_rawTex, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
  return 0.18 * c.r + 0.54 * c.g + 0.28 * c.b;
}

// Physical ray-marching occlusion toward a 2D point source (works seamlessly when origin is OFF-CANVAS!)
float computeRayOcclusion(vec2 uv, vec2 targetOrigin, bool directional, float angle, float silhouetteWeight) {
  float occ = 1.0;
  const int STEPS = 14;
  vec2 rawVec = targetOrigin - uv;
  float rawLen = length(rawVec);
  vec2 marchVec = directional
    ? vec2(sin(angle * 0.9), -cos(angle * 0.9)) * 0.58
    : (rawVec / max(rawLen, 0.001)) * min(rawLen * 0.92, 0.68);

  for (int i = 1; i <= STEPS; i++) {
    float t = float(i) / float(STEPS);
    vec2 sampleUv = uv + marchVec * t;
    if (sampleUv.y < 0.0 || sampleUv.y > 1.0 || sampleUv.x < 0.0 || sampleUv.x > 1.0) break;
    vec4 m = texture(u_maskTex, sampleUv);
    float marine = texture(u_auxTex, sampleUv).r;
    float semanticBlocker = clamp(m.r + m.g + marine * 0.88 + m.b * 0.85, 0.0, 1.0);
    float darkSil = silhouetteWeight > 0.01
      ? smoothstep(0.24, 0.05, sampleLuminance(sampleUv)) * silhouetteWeight
      : 0.0;
    float blocker = clamp(max(semanticBlocker, darkSil), 0.0, 1.0);
    // Soft exponential attenuation so shadows feel volumetric rather than hard cutouts
    occ *= (1.0 - 0.085 * blocker);
  }
  return clamp(occ, 0.18, 1.0);
}

// 5-Style Photographic Volumetric Underwater Tyndall Light Engine
vec3 computeTyndallLight(vec2 uv, float waterMask, float depthProx) {
  vec2 origin = u_sunOrigin; // Supports off-canvas coordinates [-0.6, 1.6]
  vec2 d = vec2((uv.x - origin.x) * u_aspect, uv.y - origin.y);
  float dist = length(d);
  vec2 dir = d / max(dist, 0.0005);
  float spread = clamp(u_sunSpread, 0.15, 1.5);

  // Subtle organic water-volume turbulence so rays breathe naturally along their length
  float waterTurb = 0.82 + 0.18 * fbm2D(uv * 3.8 + vec2(0.0, dist * 1.4));

  // Physically keep rays strongest in water volume & distant space, gentle wrap over close foreground
  float volumePresence = mix(0.42, 1.0, clamp(waterMask + (1.0 - depthProx) * 0.55, 0.0, 1.0));

  // Photographic underwater color palettes (controlled by u_sunWarmth)
  vec3 deepOceanBlue = vec3(0.10, 0.54, 0.86);
  vec3 turquoiseAqua = vec3(0.22, 0.82, 0.96);
  vec3 warmSunGold   = vec3(1.00, 0.91, 0.62);

  // -------------------------------------------------------------------------
  // STYLE 1: RADIAL BURST (缝隙放射光 — Ref: Sardine Sunburst / Tunnel Fan)
  // -------------------------------------------------------------------------
  if (u_sunStyle == 1) {
    // Organic liquid angular rays (softly domain-warped by distance)
    vec2 warpedDir = normalize(dir + 0.03 * vec2(fbm2D(uv * 4.5) - 0.5));
    float n = 0.0;
    n += 0.48 * angularNoise(warpedDir, 4.5);
    n += 0.30 * angularNoise(warpedDir, 10.5);
    n += 0.15 * angularNoise(warpedDir, 22.0);
    n += 0.07 * angularNoise(warpedDir, 40.0);
    float rays = smoothstep(0.22, 0.92, n);
    rays = rays * rays;

    // Smooth directional bias when sunAngle is adjusted
    float tiltBias = 1.0;
    if (abs(u_sunAngle) > 0.02) {
      vec2 prefDir = normalize(vec2(sin(u_sunAngle * 2.2), cos(u_sunAngle * 2.2)));
      float align = clamp(dot(dir, prefDir) * 0.5 + 0.5, 0.0, 1.0);
      tiltBias = mix(0.28, 1.25, pow(align, 1.6));
    }

    float reach = 0.38 + 0.62 * spread;
    float radialFade = exp(-dist / reach);
    float haloGlow = exp(-dist / (reach * 0.55)) * 0.42;
    float coreBloom = exp(-dist * 9.5) * 0.72;
    float occ = computeRayOcclusion(uv, origin, false, 0.0, 0.42);

    vec3 coreCol = mix(vec3(0.70, 0.98, 1.0), vec3(1.0, 0.96, 0.80), u_sunWarmth);
    vec3 rayCol  = mix(turquoiseAqua, warmSunGold, u_sunWarmth * 0.82);
    vec3 col = mix(rayCol, coreCol, clamp(coreBloom * 1.15, 0.0, 1.0));

    float energy = ((rays * 0.92 + haloGlow * 0.45) * radialFade * tiltBias + coreBloom * 0.52) * waterTurb * occ * volumePresence;
    return col * energy * u_sunbeams * 0.78;
  }

  // -------------------------------------------------------------------------
  // STYLE 2: CENOTE CURTAIN (天坑垂直光瀑 — Ref: Mexican Cenote fine crystal sapphire shafts)
  // -------------------------------------------------------------------------
  if (u_sunStyle == 2) {
    // Converging/slightly fanning crystal-fine shafts descending from an overhead cenote opening
    float dy = max(uv.y - origin.y, 0.02);
    float tiltRad = u_sunAngle * 0.65;
    // Gentle optical fan from overhead opening (never rigid vertical stripes!)
    float xFan = ((uv.x - origin.x) * u_aspect - dy * sin(tiltRad)) / (0.62 + 0.55 * dy);

    // Fine, translucent multi-scale optical filaments (silky, crisp, luminous sapphire-aqua)
    float f1 = valueNoise2D(vec2(xFan * 14.0 + 1.3, uv.y * 0.45));
    float f2 = valueNoise2D(vec2(xFan * 32.0 - 4.2, uv.y * 0.65));
    float f3 = valueNoise2D(vec2(xFan * 64.0 + 7.1, uv.y * 0.85));
    float filaments = pow(smoothstep(0.32, 0.88, 0.45 * f1 + 0.35 * f2 + 0.20 * f3), 1.85);

    // Smooth cavern light-cone envelope (abs() prevents NaN!)
    float curtainHalfW = (0.22 + 0.38 * spread);
    float normX = abs(xFan) / max(curtainHalfW, 0.08);
    float curtainEnv = exp(-pow(normX, 2.2));
    float softGlow = exp(-pow(normX * 0.82, 2.0)) * 0.16;

    float topFade = smoothstep(origin.y - 0.04, origin.y + 0.18, uv.y);
    float depthDecay = exp(-dy * 0.55) * (0.45 + 0.55 * smoothstep(1.02, 0.55, uv.y));
    float occ = computeRayOcclusion(uv, origin, true, u_sunAngle * 0.45, 0.28);

    vec3 deepSapphire = mix(vec3(0.05, 0.48, 0.98), vec3(0.90, 0.80, 0.48), u_sunWarmth);
    vec3 crystalCore  = mix(vec3(0.35, 0.86, 1.00), warmSunGold, u_sunWarmth);
    vec3 col = mix(deepSapphire, crystalCore, clamp(filaments * 1.15, 0.0, 1.0));

    float energy = (filaments * curtainEnv * 0.92 + softGlow * 0.38) * topFade * depthDecay * waterTurb * occ * volumePresence;
    return col * energy * u_sunbeams * 0.76;
  }

  // -------------------------------------------------------------------------
  // STYLE 3: SPOTLIGHT CONE (手电/潜艇聚光 — Ref: Shipwreck Beams)
  // -------------------------------------------------------------------------
  if (u_sunStyle == 3) {
    float rad = u_sunAngle * 2.25;
    vec2 beamDir = normalize(vec2(sin(rad), cos(rad)));
    vec2 perpDir = vec2(-beamDir.y, beamDir.x);

    float along = dot(d, beamDir);
    float perp = abs(dot(d, perpDir));
    if (along <= -0.04) return vec3(0.0);

    float forwardMask = smoothstep(-0.04, 0.05, along);
    float coneRadius = 0.018 + max(along, 0.0) * (0.09 + 0.34 * spread);
    float normPerp = perp / max(coneRadius, 0.005);

    // Smooth volumetric Gaussian core + softer outer scatter penumbra
    float innerCone = exp(-pow(normPerp, 2.1));
    float outerHaze = exp(-pow(normPerp * 0.58, 2.0)) * 0.30;
    float particulate = 0.84 + 0.16 * fbm2D(uv * 16.0 + beamDir * along * 2.5);
    float distFade = exp(-max(along, 0.0) / (0.48 + 0.58 * spread)) / (1.0 + max(along, 0.0) * 1.15);
    float lampHotspot = exp(-dist * 12.0) * 0.95;

    float occ = computeRayOcclusion(uv, origin, false, 0.0, 0.38);
    vec3 torchCore = mix(vec3(0.76, 0.96, 1.00), vec3(1.00, 0.95, 0.78), u_sunWarmth);
    vec3 torchHaze = mix(vec3(0.14, 0.66, 0.82), vec3(0.94, 0.76, 0.44), u_sunWarmth);
    vec3 col = mix(torchHaze, torchCore, clamp(innerCone * 0.72 + lampHotspot, 0.0, 1.0));

    float energy = ((innerCone + outerHaze) * particulate * distFade * forwardMask + lampHotspot * 0.50) * occ * volumePresence;
    return col * energy * u_sunbeams * 0.85;
  }

  // -------------------------------------------------------------------------
  // STYLE 4: TROPICAL WARM SUNBEAMS (浅滩暖金阳光 — Ref: Coral Reef)
  // -------------------------------------------------------------------------
  if (u_sunStyle == 4) {
    // 100% smooth polar fan (NO dy clamping -> ZERO horizontal seam anywhere!)
    vec2 downDir = normalize(vec2(sin(u_sunAngle * 1.15), cos(u_sunAngle * 1.15)));
    float cosTheta = dot(dir, downDir);
    float coneAngleMask = smoothstep(-0.15, 0.55 + 0.25 * (1.0 - clamp(spread * 0.5, 0.0, 0.8)), cosTheta);
    float fanEnvelope = pow(max(cosTheta, 0.0), 1.35 / max(spread * 0.85, 0.35));

    // Smooth wave-refracted angular shafts
    vec2 warpedDir = normalize(dir + 0.025 * vec2(fbm2D(uv * 5.0) - 0.5));
    float n = 0.0;
    n += 0.46 * angularNoise(warpedDir, 5.5);
    n += 0.32 * angularNoise(warpedDir, 13.0);
    n += 0.22 * angularNoise(warpedDir, 26.0);
    float shafts = pow(smoothstep(0.24, 0.90, n), 1.65);

    float reach = 0.55 + 0.65 * spread;
    float distFade = exp(-dist / reach) * smoothstep(1.02, 0.10, uv.y);
    float surfaceGlow = exp(-dist * 2.8) * 0.38;
    float occ = computeRayOcclusion(uv, origin, false, 0.0, 0.22);

    // Warm golden sunlit surface transitioning organically into crystal turquoise deeper down
    vec3 surfaceSun = mix(turquoiseAqua, warmSunGold, clamp(u_sunWarmth * 1.05, 0.0, 1.0));
    vec3 deepAqua   = mix(deepOceanBlue, vec3(0.42, 0.88, 0.92), u_sunWarmth * 0.65);
    vec3 col = mix(surfaceSun, deepAqua, smoothstep(0.05, 0.82, uv.y));

    float energy = ((shafts * 0.85 + 0.22) * fanEnvelope * coneAngleMask * distFade + surfaceGlow * coneAngleMask * 0.45) * waterTurb * occ * volumePresence;
    return col * energy * u_sunbeams * 0.74;
  }

  // -------------------------------------------------------------------------
  // STYLE 0: DEEP SOFT SHAFTS (深海柔和光柱 — Ref: Sardine Canopy)
  // -------------------------------------------------------------------------
  vec2 mainDir = normalize(vec2(sin(u_sunAngle * 1.2), cos(u_sunAngle * 1.2)));
  float cosA = dot(dir, mainDir);
  float softFan = pow(max(cosA, 0.0), 1.5 / max(spread * 0.9, 0.35));

  float n = 0.0;
  n += 0.52 * angularNoise(dir, 4.2 / max(spread * 0.75, 0.45));
  n += 0.32 * angularNoise(dir, 9.5 / max(spread * 0.75, 0.45));
  n += 0.16 * angularNoise(dir, 19.0);
  float shafts = pow(smoothstep(0.25, 0.90, n), 1.65);

  float reach = 0.65 + 0.70 * spread;
  float distFade = exp(-dist / reach) * smoothstep(1.02, 0.06, uv.y);
  float occ = computeRayOcclusion(uv, origin, false, 0.0, 0.20);

  vec3 deepTint = mix(vec3(0.14, 0.58, 0.84), vec3(0.09, 0.44, 0.72), clamp(u_oceanHue, 0.0, 1.0));
  vec3 col = mix(deepTint, warmSunGold * 0.85, u_sunWarmth * 0.75);
  float energy = (shafts * 0.82 + 0.18) * softFan * distFade * waterTurb * occ * volumePresence;
  return col * energy * u_sunbeams * 0.58;
}

// 9-tap Gaussian feather for silky underwater optical layer transitions (eliminates hard cutout edges!)
vec4 sampleMaskFeathered(vec2 uv, float radiusPx) {
  vec2 r = u_texelSize * radiusPx;
  vec2 d = r * 0.7071;
  vec4 c = texture(u_maskTex, clamp(uv, vec2(0.0), vec2(1.0))) * 0.28;
  c += (texture(u_maskTex, clamp(uv + vec2( r.x, 0.0), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2(-r.x, 0.0), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2(0.0,  r.y), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2(0.0, -r.y), vec2(0.0), vec2(1.0)))) * 0.11;
  c += (texture(u_maskTex, clamp(uv + vec2( d.x,  d.y), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2(-d.x,  d.y), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2( d.x, -d.y), vec2(0.0), vec2(1.0))) +
        texture(u_maskTex, clamp(uv + vec2(-d.x, -d.y), vec2(0.0), vec2(1.0)))) * 0.07;
  return c;
}

float sampleMarineFeathered(vec2 uv, float radiusPx) {
  vec2 r = u_texelSize * radiusPx;
  vec2 d = r * 0.7071;
  float c = texture(u_auxTex, clamp(uv, vec2(0.0), vec2(1.0))).r * 0.28;
  c += (texture(u_auxTex, clamp(uv + vec2( r.x, 0.0), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2(-r.x, 0.0), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2(0.0,  r.y), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2(0.0, -r.y), vec2(0.0), vec2(1.0))).r) * 0.11;
  c += (texture(u_auxTex, clamp(uv + vec2( d.x,  d.y), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2(-d.x,  d.y), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2( d.x, -d.y), vec2(0.0), vec2(1.0))).r +
        texture(u_auxTex, clamp(uv + vec2(-d.x, -d.y), vec2(0.0), vec2(1.0))).r) * 0.07;
  return c;
}

vec3 gradePixel(vec2 uv) {
  vec3 raw = texture(u_rawTex, uv).rgb;
  vec4 masksTight = sampleMaskFeathered(uv, 2.6);
  vec4 masksWide  = sampleMaskFeathered(uv, 7.2);
  float marineMask = sampleMarineFeathered(uv, 2.8);

  float skinMask = masksTight.r;
  float suitMask = masksTight.g;
  float reefMask = masksWide.b;
  float depthProx = texture(u_maskTex, uv).a; // 1.0 = near strobe, 0.0 = far open ocean

  // Normalize feathered foreground masks smoothly so total <= 1.0 with zero dark/bright seam
  float diverTotal = skinMask + suitMask;
  float nonDiverSpace = clamp(1.0 - diverTotal, 0.0, 1.0);
  marineMask = min(marineMask, nonDiverSpace);
  reefMask = min(reefMask, clamp(nonDiverSpace - marineMask, 0.0, 1.0));
  float waterMask = clamp(1.0 - diverTotal - marineMask - reefMask, 0.0, 1.0);

  vec2 off = u_texelSize * 2.5;
  float lumCenter = 0.18 * raw.r + 0.54 * raw.g + 0.28 * raw.b;
  float lumBlur = 0.25 * (
    sampleLuminance(uv + vec2(off.x, 0.0)) +
    sampleLuminance(uv - vec2(off.x, 0.0)) +
    sampleLuminance(uv + vec2(0.0, off.y)) +
    sampleLuminance(uv - vec2(0.0, off.y))
  );
  float highFreqDetail = lumCenter - lumBlur;
  // Dampen sharpening along layer transition seams so boundaries never get an artificial halo/outline!
  float dominantLayer = max(max(skinMask, suitMask), max(marineMask, max(reefMask, waterMask)));
  float safeDetail = highFreqDetail * smoothstep(0.46, 0.92, dominantLayer);

  // Normalized ambient water chromaticity for adaptive white-balance neutralization
  float wLum = max(0.18 * u_waterRgb.r + 0.54 * u_waterRgb.g + 0.28 * u_waterRgb.b, 0.12);
  vec3 waterCast = clamp(u_waterRgb / wLum, vec3(0.22, 0.65, 0.75), vec3(0.95, 1.45, 1.65));

  // =========================================================================
  // 0. SCENE-ADAPTIVE AUTO-LEVELS BASE (自适应黑白场净水基底：去灰雾、提通透、绝不越调越暗)
  // =========================================================================
  float dehazeAmt = clamp(u_dehaze, 0.0, 1.4);
  float blackFloor = clamp(u_lumaP02 * 0.72, 0.0, 0.14) * min(dehazeAmt, 1.0);
  float whiteCeil = clamp(max(u_lumaP98, blackFloor + 0.42), 0.60, 0.98);
  float rangeScale = 1.0 / max(whiteCeil - blackFloor, 0.42);
  // Gently anchor dynamic range (65% blend so original tonal subtlety is preserved)
  vec3 stretched = clamp((raw - vec3(blackFloor * 0.68)) * mix(1.0, rangeScale, 0.55 * min(dehazeAmt, 1.0)), 0.0, 1.18);
  float autoLum = 0.18 * stretched.r + 0.54 * stretched.g + 0.28 * stretched.b;

  // =========================================================================
  // 1. CRYSTAL-CLEAR LUMINOUS WATER LAYER (玻璃海通透水体：去浑绿散射雾 + 保留上层通透光感 + 柔滑降噪)
  // =========================================================================
  vec3 veil = u_waterRgb * (0.095 * dehazeAmt);
  vec3 water = max(vec3(0.0), (stretched - veil) / max(vec3(0.32), 1.0 - veil));
  // Subtle micro-clarity without crushing midtones (gamma max 1.08 instead of 1.22!)
  water = pow(clamp(water, 0.0, 1.15), vec3(1.0 + 0.07 * dehazeAmt));

  // Clean HSL-style Green-to-Crystal-Blue rotation + Depth-Driven Hue Shift (Martin Zapanta signature!):
  // Upper water stays luminous turquoise-sapphire (G/B ~0.78-0.86), deep abyss shifts purer indigo-blue (G/B ~0.62-0.66)!
  float greenExcess = clamp(u_greenCast * 1.4, 0.0, 0.85);
  float hueStrength = clamp(u_oceanHue * 0.78 + greenExcess * 0.35, 0.0, 1.0);
  float abyssShift = smoothstep(0.15, 0.96, uv.y) * clamp(u_abyssalGradient, 0.0, 1.15);
  float targetGBTop = mix(0.88, 0.76, clamp(u_oceanHue * 0.85, 0.0, 1.0));
  float targetGBBot = mix(0.76, 0.62, clamp(u_oceanHue * 0.90, 0.0, 1.0));
  float targetGB = mix(targetGBTop, targetGBBot, abyssShift);
  float waterEnergy = max(water.b, water.g * 0.92);
  float cleanB = mix(water.b, waterEnergy * mix(1.03, 1.09, clamp(u_oceanHue, 0.0, 1.0)), hueStrength * 0.85);
  float cleanG = mix(water.g, cleanB * targetGB, hueStrength * 0.90);
  float cleanR = water.r * mix(0.92, 0.56, clamp(u_oceanHue * 0.75 + abyssShift * 0.15, 0.0, 1.0));
  water = vec3(cleanR, cleanG, cleanB);

  // Adaptive dark-photo protection + luminous top-to-deep ocean gradient (top=1.04 bright glass -> bottom=0.38..0.60 abyss)
  float darkProtect = smoothstep(0.16, 0.42, min(u_sceneLuma, wLum));
  float effectiveEv = u_ambientEv < 0.0 ? u_ambientEv * mix(0.45, 0.95, darkProtect) : u_ambientEv;
  float shutterGain = exp2(effectiveEv);
  float abyssFloor = mix(0.62, 0.34, clamp((u_abyssalGradient - 0.35) * 1.4, 0.0, 1.0));
  float verticalDepth = mix(1.0, mix(1.04, abyssFloor, smoothstep(0.08, 0.98, uv.y)), clamp(u_abyssalGradient, 0.0, 1.20));
  water = water * shutterGain * verticalDepth;

  // Gently smooth fine particulate/noise in pure open water so the sharp subject POPS off the page!
  float openWaterSmooth = smoothstep(0.60, 0.92, waterMask);
  water = max(vec3(0.0), water - vec3(highFreqDetail * 0.22 * openWaterSmooth));

  // Subject-First Visual Hierarchy Multipliers (克制自然的主角提亮，避免小人物过曝像贴纸!)
  float diverHeroBoost  = (u_heroMode == 0) ? mix(1.04, 1.10, clamp(1.0 + effectiveEv * 0.8, 0.0, 1.0)) : 1.00;
  float marineHeroBoost = (u_heroMode == 1) ? 1.14 : (u_heroMode == 0 ? 0.95 : 1.04);
  float reefHeroBoost   = (u_heroMode == 2) ? 1.14 : (u_heroMode == 0 ? 0.94 : 1.04);

  // =========================================================================
  // 2. BARE SKIN LAYER (自然水下肤色融合：去除水体灰雾锚定黑场，发/面镜纯黑 + 暗部冷海融合 + 中调自然古铜)
  // =========================================================================
  float moodySkin = clamp(-effectiveEv * 1.10, 0.0, 1.0);
  float skinVeil = mix(0.10, 0.24, moodySkin * 0.65 + 0.35) * wLum * dehazeAmt;
  float cleanSkinLum = max(0.0, autoLum - skinVeil) / max(0.36, 1.0 - skinVeil);
  float skinGamma = mix(1.02, 1.48, moodySkin) + 0.32 * u_skinContrast;
  float liftedSkin = pow(clamp(cleanSkinLum, 0.0, 1.0), skinGamma);
  float sculptedLum = clamp(liftedSkin * 0.90 + 0.10 * smoothstep(0.18, 0.94, cleanSkinLum), 0.0, 1.04);
  sculptedLum = clamp(sculptedLum + safeDetail * (0.36 + 0.22 * u_skinContrast), 0.0, 1.06);
  // Gentle filmic highlight rolloff (preserves luminous sunlit shoulders without chalky clipping)
  sculptedLum = sculptedLum / (1.0 + 0.18 * sculptedLum);

  // Physically harmonious underwater skin chroma:
  // - Deep shadows / black hair / black dive mask (lum < 0.14): crisp neutral-black (ZERO muddy brown or gray!)
  // - Midtones: natural restrained underwater bronze (R/G ~ 1.09-1.14, harmonizes seamlessly with deep blue water)
  // - Highlights: clean luminous sunlit skin (R/G ~ 1.06-1.08)
  float residualWarmth = clamp((raw.r / max(lumCenter, 0.08)) - 0.22, -0.04, 0.14);
  vec3 coolShadowTone  = vec3(0.95, 0.99, 1.05);
  vec3 fairMidTone     = vec3(1.10, 0.98, 0.93);
  vec3 bronzeMidTone   = vec3(1.18, 0.96, 0.89);
  vec3 sunlitHighlight = vec3(1.08, 0.99, 0.96);

  float warmAmt = clamp(u_skinWarmth * 0.88, 0.0, 1.15);
  vec3 midTone = mix(fairMidTone, bronzeMidTone, warmAmt);
  float shadowWarmMask = smoothstep(0.05, 0.22, sculptedLum);
  vec3 skinTint = mix(coolShadowTone, midTone, shadowWarmMask);
  skinTint = mix(skinTint, sunlitHighlight, smoothstep(0.42, 0.86, sculptedLum) * 0.62);
  skinTint = mix(skinTint, mix(vec3(1.0), skinTint, 0.80), moodySkin * 0.55);
  skinTint.r += residualWarmth * 0.10 * shadowWarmMask;

  // Match skin exposure naturally to ambient shutter (deep-water scenes keep rich bronze depth, never washed-out gray)
  float skinExposure = mix(0.94, 0.72, clamp(-effectiveEv * 0.85, 0.0, 1.0)) * diverHeroBoost;
  vec3 strobeSkin = sculptedLum * skinTint * skinExposure * (0.58 + 0.42 * u_skinStrobe);
  // Subtle ambient water spill along feathered silhouette edges & deep shadow crevices
  float skinShadowFactor = 1.0 - smoothstep(0.08, 0.32, sculptedLum);
  float skinEdgeFactor = 1.0 - smoothstep(0.45, 0.92, skinMask);
  float ambientWrap = clamp(0.05 * skinShadowFactor + 0.12 * skinEdgeFactor, 0.0, 0.20);
  strobeSkin = mix(strobeSkin, water * mix(0.78, 1.00, skinEdgeFactor), ambientWrap);
  vec3 skinFinal = mix(water, strobeSkin, clamp(u_skinStrobe, 0.0, 1.0));

  // =========================================================================
  // 3. ANY-COLOR WETSUIT & DIVE GEAR LAYER (暗部细节保护：黑潜服看清褶皱装备，暗调模式下沉稳墨黑不发灰)
  // =========================================================================
  float suitHaze = 0.09 * wLum * dehazeAmt;
  vec3 dehazedSuit = max(vec3(0.0), (stretched - veil * 1.05) / max(vec3(0.32), 1.0 - veil * 1.05));
  float suitLum = max(0.0, autoLum - suitHaze) / max(0.34, 1.0 - suitHaze);

  // Rich velvety black in moody presets (ev < -0.45), lifted shadow detail in bright crystal presets!
  float moodySuitFactor = clamp(-effectiveEv * 1.15, 0.0, 1.0);
  float darkSuitToe = pow(clamp(suitLum, 0.0, 1.0), mix(1.08, 1.55, moodySuitFactor) + 0.18 * u_suitRestore);
  float shadowLiftSuit = darkSuitToe * mix(0.74, 0.42, moodySuitFactor) + smoothstep(0.02, 0.25, suitLum) * mix(0.055, 0.012, moodySuitFactor);
  float brightSuitCurve = pow(clamp(suitLum, 0.0, 1.0), 0.94);
  // Prevent bright cyan open-water pixels in feathered suit edges from ever triggering bright-white suit halos!
  float suitCyanEx = 0.5 * (raw.g + raw.b) - raw.r;
  float nonCyanSuit = 1.0 - smoothstep(0.18, 0.34, suitCyanEx);
  float suitCore = smoothstep(0.45, 0.85, suitMask);
  float isBrightSuit = smoothstep(wLum * 0.80, wLum * 1.30, lumCenter) * nonCyanSuit * suitCore;
  float balancedSuitLum = mix(shadowLiftSuit, brightSuitCurve * 0.98, isBrightSuit);
  balancedSuitLum = clamp(balancedSuitLum + safeDetail * 0.62, 0.02, 1.12);

  vec3 rawChroma = dehazedSuit / max(0.299 * dehazedSuit.r + 0.587 * dehazedSuit.g + 0.114 * dehazedSuit.b, 0.06);
  vec3 gentleWb = vec3(rawChroma.r * 1.24, rawChroma.g * 0.95, rawChroma.b * 0.97);
  float gNorm = max(0.299 * gentleWb.r + 0.587 * gentleWb.g + 0.114 * gentleWb.b, 0.08);
  gentleWb /= gNorm;

  vec3 neutralSheen = mix(vec3(0.84, 0.94, 1.05), vec3(0.96, 0.98, 1.02), isBrightSuit);
  float nonSpec = 1.0 - smoothstep(0.68, 0.90, lumCenter);
  float warmDye = smoothstep(0.36, 0.84, raw.r / max(raw.g, 0.08)) * nonSpec;
  vec3 finalSuitChroma = mix(neutralSheen, clamp(gentleWb, 0.48, 1.42), warmDye * 0.80);

  float suitExposure = 1.02 * mix(1.0, diverHeroBoost, isBrightSuit * 0.65 + 0.25);
  vec3 restoredSuit = balancedSuitLum * finalSuitChroma * suitExposure;
  vec3 suitFinal = mix(water, restoredSuit, clamp(u_suitRestore, 0.0, 1.0));

  // =========================================================================
  // 4. SPECIES-AWARE LUMINOUS MARINE LIFE LAYER (冷银蓝鲨/鲸豚绝不发褐 + 暖彩海龟/热带鱼鲜活立体)
  // =========================================================================
  float marineNear = pow(clamp(depthProx * 1.15, 0.0, 1.0), u_depthFalloff * 0.58);
  vec3 marineDehazed = max(vec3(0.0), (stretched - veil * 0.95) / max(vec3(0.30), 1.0 - veil * 0.95));
  float marineLum = 0.18 * marineDehazed.r + 0.54 * marineDehazed.g + 0.28 * marineDehazed.b;
  // Crisp micro-contrast on scales, gills, eyes & fins
  float crispLum = clamp(pow(clamp(marineLum, 0.0, 1.05), 0.96) + safeDetail * (1.05 * u_rockClarity + 0.80 * u_marineClarity), 0.0, 1.15);

  // Per-pixel Fish Body vs Inter-Fish Open Blue Water separator
  vec3 rawChromaNorm = raw / max(lumCenter, 0.06);
  float waterChromaDist = length(rawChromaNorm - waterCast);
  float cyanExcess = 0.5 * (raw.g + raw.b) - raw.r;
  float nonCyanWater = 1.0 - smoothstep(0.20, 0.38, cyanExcess);
  float neutralLift = smoothstep(0.10, 0.34, waterChromaDist) * (0.42 + 0.58 * nonCyanWater);
  float scaleEdge = smoothstep(0.010, 0.042, abs(highFreqDetail));
  float brightFlank = smoothstep(wLum * 0.80, wLum * 1.32, lumCenter) * nonCyanWater;
  float nonDarkWater = smoothstep(0.07, 0.22, marineLum);
  float fishBodyWeight = clamp(max(neutralLift, max(brightFlank * 0.94, scaleEdge * 0.80)), 0.0, 1.0) * nonDarkWater;

  // Distinguish naturally WARM species (turtles, butterflyfish, clownfish) vs COOL/PELAGIC species (blue shark, whale, jackfish)!
  float nonBlown = 1.0 - smoothstep(0.60, 0.84, lumCenter);
  float warmSpecies = smoothstep(0.62, 0.90, raw.r / max(raw.g, 0.08)) * nonBlown;

  // Warm species: clean Sea-thru depth-aware warm recovery (vibrant amber/gold/orange, never muddy!)
  vec3 mRel = marineDehazed / max(marineLum, 0.06);
  float km = clamp(u_marineClarity, 0.0, 1.25);
  vec3 warmTrueColor = crispLum * vec3(
    mix(mRel.r, clamp(mRel.r / max(waterCast.r, 0.52), 0.55, 1.48), 0.55 * km * nonBlown),
    mix(mRel.g, mRel.g / max(waterCast.g, 0.86), 0.45 * km),
    mix(mRel.b, mRel.b * 0.94, 0.40 * km)
  );
  // Subtle vibrance boost on warm tropical species
  float wGray = dot(warmTrueColor, vec3(0.299, 0.587, 0.114));
  warmTrueColor = mix(vec3(wGray), warmTrueColor, 1.14);

  // Cool/Pelagic species (blue shark, blue whale, manta, jackfish):
  // NEVER force dirty red/brown into sleek oceanic blue-silver skin! Keep crisp metallic ocean silver-sapphire sheen!
  float sCurve = smoothstep(0.08, 0.94, crispLum);
  float silverCore = mix(crispLum * 0.96, sCurve * 1.12, 0.45);
  float specularGlint = pow(smoothstep(0.32, 0.86, crispLum), 1.35) * (0.20 + 0.22 * clamp(u_marineSilver, 0.0, 1.4));
  float silverLum = clamp(silverCore + specularGlint + highFreqDetail * (0.90 * u_marineSilver), 0.0, 1.24);
  // Clean steel-sapphire shadows -> luminous neutral-silver flanks (zero brown/green cast!)
  vec3 pelagicTint = mix(vec3(0.64, 0.82, 0.98), vec3(0.96, 0.99, 1.03), smoothstep(0.20, 0.68, crispLum));
  vec3 pelagicNatural = mix(marineDehazed * vec3(0.95, 1.00, 1.06), silverLum * pelagicTint, clamp(0.45 + 0.50 * u_marineSilver, 0.0, 0.95));

  vec3 litMarine = mix(pelagicNatural, warmTrueColor, warmSpecies) * marineHeroBoost;
  vec3 perPixelMarine = mix(water, litMarine, fishBodyWeight);
  vec3 marineDepthBlended = mix(water, perPixelMarine, clamp(marineNear * 0.72 + 0.28, 0.0, 1.0));

  if (u_marineSubtype == 1) {
    // JACKFISH STORM: Chrome-silver near flanks (Filmic highlight protection, zero green cast) -> smooth 3D depth fade to sapphire silhouette!
    float jackLum = clamp(silverCore + specularGlint * 1.15 + safeDetail * (1.05 * u_marineSilver + 0.45 * u_rockClarity), 0.0, 1.30);
    jackLum = jackLum / (1.0 + 0.18 * jackLum);
    vec3 chromeTint = mix(vec3(0.68, 0.80, 0.90), vec3(0.98, 1.00, 1.02), smoothstep(0.20, 0.68, crispLum));
    vec3 chromeFish = jackLum * chromeTint * marineHeroBoost;
    float jackNear = smoothstep(0.16, 0.62, depthProx * mix(1.15, 0.85, clamp(u_depthFalloff - 0.8, 0.0, 1.0)));
    float jackWeight = clamp(fishBodyWeight * 0.88 + 0.12, 0.0, 1.0) * jackNear;
    marineDepthBlended = mix(water, chromeFish, jackWeight);
  } else if (u_marineSubtype == 2) {
    // SARDINE BAITBALL: Electric aqua-silver micro-shimmer on sunlit scales + deep indigo volume in backlit core (NEVER gray/brown!)
    float scaleSparkle = smoothstep(0.008, 0.042, abs(highFreqDetail)) * smoothstep(0.18, 0.72, marineLum);
    float darkCore = 1.0 - smoothstep(0.08, 0.34, marineLum);
    vec3 deepWall = water * mix(vec3(1.0), vec3(0.76, 0.88, 1.04), darkCore * 0.72);
    vec3 shimmerCol = vec3(0.76, 0.96, 1.04) * (0.28 + 0.42 * clamp(u_marineSilver, 0.0, 1.4));
    vec3 sardineLit = deepWall + shimmerCol * scaleSparkle + vec3(0.65, 0.90, 1.00) * max(highFreqDetail, 0.0) * (1.25 * u_marineSilver);
    marineDepthBlended = clamp(sardineLit, 0.0, 1.15);
  }

  vec3 marineFinal = mix(water, marineDepthBlended, clamp(u_marineClarity, 0.0, 1.0));

  // =========================================================================
  // 5. VIVID & DIMENSIONAL REEF / CORAL LAYER (保暗部细节、唤醒暖色珊瑚绝不压成死黑!)
  // =========================================================================
  float nearWeight = pow(clamp(depthProx * 1.12, 0.0, 1.0), u_depthFalloff * 0.85);
  vec3 reefDehazed = max(vec3(0.0), (stretched - veil * 0.85) / max(vec3(0.32), 1.0 - veil * 0.85));
  float rockLum = 0.18 * reefDehazed.r + 0.54 * reefDehazed.g + 0.28 * reefDehazed.b;
  // Shadow-preserving clarity (gamma 1.04 instead of 1.56 so yellow brain coral & seabed stay luminous!)
  rockLum = pow(clamp(rockLum, 0.0, 1.10), 1.04 + 0.12 * dehazeAmt);
  rockLum = clamp(rockLum + safeDetail * (1.15 * u_rockClarity * nearWeight), 0.0, 1.12);

  float rockExposure = mix(1.00, 0.80, clamp(-effectiveEv * 0.50, 0.0, 1.0)) * reefHeroBoost;
  vec3 neutralStone = rockLum * rockExposure * vec3(0.88, 0.96, 1.04);

  // Sea-thru depth-aware coral color restoration (proportional to actual water red-loss; NEVER tints white sand/highlights pink!)
  vec3 rChroma = reefDehazed / max(0.18 * reefDehazed.r + 0.54 * reefDehazed.g + 0.28 * reefDehazed.b, 0.06);
  float redDeficit = clamp((waterCast.g - waterCast.r) / max(waterCast.g, 0.15), 0.0, 1.0);
  float nonWhiteReef = 1.0 - smoothstep(0.62, 0.86, rockLum);
  float rGain = 1.0 + redDeficit * mix(0.28, 0.62, nearWeight) * nonWhiteReef;
  vec3 coralRestored = rockLum * rockExposure * vec3(
    clamp(rChroma.r * rGain, 0.45, 1.48),
    clamp(rChroma.g * mix(0.98, 0.92, clamp(greenExcess, 0.0, 1.0)), 0.45, 1.22),
    clamp(rChroma.b * mix(0.98, 0.92, redDeficit), 0.45, 1.18)
  );
  float cGray = dot(coralRestored, vec3(0.299, 0.587, 0.114));
  coralRestored = mix(vec3(cGray), coralRestored, 1.0 + 0.22 * clamp(u_reefVibrance, 0.0, 1.2));

  vec3 litReef;
  if (u_reefVibrance >= 0.0) {
    litReef = mix(neutralStone, coralRestored, clamp(u_reefVibrance, 0.0, 1.25));
  } else {
    // Martin Zapanta Grand-Scale Slate Cliff: strip green/yellow distraction, keep crisp cool slate-blue stone!
    float gray = dot(neutralStone, vec3(0.299, 0.587, 0.114));
    float slateMix = clamp(-u_reefVibrance * 2.2, 0.0, 0.96);
    float cliffDepthDarken = mix(0.88, 0.52, clamp(-effectiveEv * 0.95, 0.0, 1.0));
    vec3 slateStone = vec3(gray) * vec3(0.72, 0.90, 1.08) * cliffDepthDarken * mix(1.0, verticalDepth, 0.55);
    litReef = mix(neutralStone, slateStone, slateMix);
  }

  // Smooth 3D depth falloff: mid/far reef fades directly into ambient background water (no forced gray floor!)
  float reefDepthBlend = smoothstep(0.18, 0.72, nearWeight);
  vec3 reefTarget = mix(water, litReef, reefDepthBlend);
  vec3 reefFinal = mix(water, reefTarget, clamp(u_reefNeutralize, 0.0, 1.0));

  // =========================================================================
  // 6. COMPOSITE ALL 5 SEMANTIC LAYERS + VOLUMETRIC GOD RAYS + FILMIC POLISH
  // =========================================================================
  vec3 composite =
    water * waterMask +
    reefFinal * reefMask +
    marineFinal * marineMask +
    suitFinal * suitMask +
    skinFinal * skinMask;

  if (u_sunbeams > 0.01) {
    // NEVER paint Tyndall light onto pure-black phone screenshot letterbox bars!
    float nonBlackBar = smoothstep(0.015, 0.055, lumCenter);
    vec3 tyndall = computeTyndallLight(uv, waterMask, depthProx) * nonBlackBar;
    composite += tyndall * (1.0 - clamp(composite, 0.0, 1.0) * 0.45);
  }

  // Subtle natural optical vignette to gently draw the eye toward the center/subject
  vec2 centered = (uv - 0.5) * vec2(1.0, 0.92);
  float vig = 1.0 - 0.12 * dot(centered, centered);
  composite *= vig;

  // Photographic Filmic Highlight Roll-off (keeps midtones sparkling & crisp, smoothly rolls off highlights > 0.82!)
  vec3 softHi = mix(composite, 0.82 + (composite - 0.82) / (1.0 + (composite - 0.82) * 2.4), step(vec3(0.82), composite));
  return clamp(softHi, 0.0, 1.0);
}

vec3 renderInspectOverlay(vec2 uv, vec3 graded) {
  vec3 raw = texture(u_rawTex, uv).rgb;
  vec4 m = texture(u_maskTex, uv);
  float marine = texture(u_auxTex, uv).r;
  vec3 base = raw * 0.28;
  float grayBase = dot(raw, vec3(0.299, 0.587, 0.114)) * 0.42;

  if (u_inspectMode == 1) {
    // 5-Layer Semantic Composite Overlay
    float water = clamp(1.0 - m.r - m.g - marine - m.b, 0.0, 1.0);
    return clamp(
      base +
      m.r * vec3(1.00, 0.42, 0.20) * 0.85 +     // Coral-Orange = Diver Bare Skin
      m.g * vec3(0.78, 0.30, 1.00) * 0.82 +     // Violet = Any-Color Suit & Dive Gear (Fins/Mask)
      marine * vec3(0.05, 0.88, 0.96) * 0.82 +  // Bright Cyan-Aqua = Marine Life (Whale/Shark/Turtle/Fish)
      m.b * vec3(0.20, 0.88, 0.48) * 0.78 +     // Emerald = Coral Reef / Rock
      water * vec3(0.08, 0.32, 0.78) * 0.38,    // Deep Blue = Open Water
      0.0, 1.0
    );
  }
  if (u_inspectMode == 2) {
    return mix(vec3(grayBase), vec3(1.0, 0.38, 0.18), m.r);
  }
  if (u_inspectMode == 3) {
    return mix(vec3(grayBase), vec3(0.76, 0.28, 1.0), m.g);
  }
  if (u_inspectMode == 4) {
    return mix(vec3(grayBase), vec3(0.06, 0.88, 0.98), marine);
  }
  if (u_inspectMode == 5) {
    return mix(vec3(grayBase), vec3(0.18, 0.90, 0.50), m.b);
  }
  if (u_inspectMode == 6) {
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
    vec3 raw = texture(u_rawTex, v_uv).rgb;
    vec3 col = v_uv.x < u_splitPos ? raw : aiGraded;
    outColor = vec4(col, 1.0);
    return;
  }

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
  private auxTex: WebGLTexture | null = null;
  private refTex: WebGLTexture | null = null;
  private hasRef = false;
  private imgWidth = 1;
  private imgHeight = 1;
  private waterRgb: [number, number, number] = [0.10, 0.55, 0.72];
  private sceneLuma = 0.38;
  private lumaP02 = 0.04;
  private lumaP98 = 0.92;
  private greenCast = 0.0;
  private autoHero: 'diver' | 'marine' | 'reef' | 'water' = 'diver';
  private marineSubtype = 0;
  private quadBuffer: WebGLBuffer | null = null;
  private uniformCache = new Map<string, WebGLUniformLocation | null>();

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

  private getUniform(name: string): WebGLUniformLocation | null {
    if (!this.uniformCache.has(name)) {
      this.uniformCache.set(name, this.gl.getUniformLocation(this.program, name));
    }
    return this.uniformCache.get(name) ?? null;
  }

  dispose(): void {
    const gl = this.gl;
    if (this.rawTex) { gl.deleteTexture(this.rawTex); this.rawTex = null; }
    if (this.maskTex) { gl.deleteTexture(this.maskTex); this.maskTex = null; }
    if (this.auxTex) { gl.deleteTexture(this.auxTex); this.auxTex = null; }
    if (this.refTex) { gl.deleteTexture(this.refTex); this.refTex = null; }
    if (this.quadBuffer) { gl.deleteBuffer(this.quadBuffer); this.quadBuffer = null; }
    gl.deleteProgram(this.program);
    this.uniformCache.clear();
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
    this.quadBuffer = buf;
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

  private createBlackTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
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

  async loadScene(
    rawUrl: string,
    maskUrl: string,
    auxUrl?: string | null,
    refUrl?: string | null,
    waterRgb?: number[],
    sceneLuma?: number,
    autoHero?: string,
    sceneStats?: { lumaP02?: number; lumaP98?: number; greenCast?: number; marineSubtype?: string }
  ): Promise<{ width: number; height: number }> {
    const gl = this.gl;
    const [rawImg, maskImg, auxImg, refImg] = await Promise.all([
      this.loadImage(rawUrl),
      this.loadImage(maskUrl),
      auxUrl ? this.loadImage(auxUrl) : Promise.resolve(null),
      refUrl ? this.loadImage(refUrl) : Promise.resolve(null),
    ]);

    if (this.rawTex) gl.deleteTexture(this.rawTex);
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    if (this.auxTex) gl.deleteTexture(this.auxTex);
    if (this.refTex) gl.deleteTexture(this.refTex);

    this.imgWidth = rawImg.naturalWidth;
    this.imgHeight = rawImg.naturalHeight;
    this.canvas.width = this.imgWidth;
    this.canvas.height = this.imgHeight;

    if (waterRgb && waterRgb.length === 3) {
      this.waterRgb = [waterRgb[0], waterRgb[1], waterRgb[2]];
    }
    if (typeof sceneLuma === 'number' && sceneLuma > 0) {
      this.sceneLuma = sceneLuma;
    }
    if (autoHero === 'diver' || autoHero === 'marine' || autoHero === 'reef' || autoHero === 'water') {
      this.autoHero = autoHero;
    }
    this.lumaP02 = typeof sceneStats?.lumaP02 === 'number' ? sceneStats.lumaP02 : 0.04;
    this.lumaP98 = typeof sceneStats?.lumaP98 === 'number' ? sceneStats.lumaP98 : 0.92;
    this.greenCast = typeof sceneStats?.greenCast === 'number' ? sceneStats.greenCast : 0.0;
    this.marineSubtype =
      sceneStats?.marineSubtype === 'jackfish_school'
        ? 1
        : sceneStats?.marineSubtype === 'sardine_baitball'
          ? 2
          : 0;

    this.rawTex = this.createTextureFromImage(rawImg);
    this.maskTex = this.createTextureFromImage(maskImg);
    this.auxTex = auxImg ? this.createTextureFromImage(auxImg) : this.createBlackTexture();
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
    if (!this.rawTex || !this.maskTex || !this.auxTex || !this.refTex) return;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.program);

    const set1f = (name: string, val: number) => gl.uniform1f(this.getUniform(name), val);
    const set1i = (name: string, val: number) => gl.uniform1i(this.getUniform(name), val);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rawTex);
    set1i('u_rawTex', 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
    set1i('u_maskTex', 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.auxTex);
    set1i('u_auxTex', 2);

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.refTex);
    set1i('u_refTex', 3);

    set1i('u_hasRef', this.hasRef ? 1 : 0);
    gl.uniform2f(this.getUniform('u_texelSize'), 1.0 / this.imgWidth, 1.0 / this.imgHeight);
    gl.uniform3f(
      this.getUniform('u_waterRgb'),
      this.waterRgb[0],
      this.waterRgb[1],
      this.waterRgb[2]
    );
    set1f('u_sceneLuma', this.sceneLuma);
    set1f('u_lumaP02', this.lumaP02);
    set1f('u_lumaP98', this.lumaP98);
    set1f('u_greenCast', this.greenCast);
    const resolvedHero: string = params.heroFocus === 'auto' ? this.autoHero : params.heroFocus;
    const heroMap: Record<string, number> = { diver: 0, marine: 1, reef: 2, water: 3 };
    set1i('u_heroMode', heroMap[resolvedHero] ?? 3);
    set1i('u_marineSubtype', this.marineSubtype);
    set1f('u_splitPos', options.splitPos);
    set1i('u_compareMode', options.compareMode);

    const inspectMap: Record<MaskInspectMode, number> = {
      none: 0,
      composite: 1,
      skin: 2,
      suit: 3,
      marine: 4,
      reef: 5,
      depth: 6,
    };
    set1i('u_inspectMode', inspectMap[options.inspectMode]);

    set1f('u_skinStrobe', params.skinStrobe);
    set1f('u_skinWarmth', params.skinWarmth);
    set1f('u_skinContrast', params.skinContrast);
    set1f('u_suitRestore', params.suitRestore);

    set1f('u_marineClarity', params.marineClarity);
    set1f('u_marineSilver', params.marineSilver);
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

    const sunStyleMap: Record<TyndallStyle, number> = {
      deep_soft: 0,
      radial_burst: 1,
      cenote_curtain: 2,
      spotlight_cone: 3,
      tropical_warm: 4,
    };
    set1i('u_sunStyle', sunStyleMap[params.sunStyle] ?? 0);
    gl.uniform2f(
      this.getUniform('u_sunOrigin'),
      params.sunOriginX,
      params.sunOriginY
    );
    set1f('u_sunSpread', params.sunSpread);
    set1f('u_sunWarmth', params.sunWarmth);
    set1f('u_aspect', this.imgWidth / Math.max(this.imgHeight, 1));

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  exportFullResDataUrl(params: GradingParams): string {
    this.render(params, { splitPos: 0, compareMode: 2, inspectMode: 'none' });
    return this.canvas.toDataURL('image/png');
  }
}
