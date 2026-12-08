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
uniform int u_heroMode;         // 0: diver is hero (brightest!), 1: marine is hero, 2: reef is hero, 3: balanced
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

vec3 gradePixel(vec2 uv) {
  vec3 raw = texture(u_rawTex, uv).rgb;
  vec4 masks = texture(u_maskTex, uv);
  float marineMask = texture(u_auxTex, uv).r;

  float skinMask = masks.r;
  float suitMask = masks.g;
  float reefMask = masks.b;
  float depthProx = masks.a; // 1.0 = near strobe, 0.0 = far open ocean
  float waterMask = clamp(1.0 - skinMask - suitMask - marineMask - reefMask, 0.0, 1.0);

  vec2 off = u_texelSize * 2.5;
  float lumCenter = 0.18 * raw.r + 0.54 * raw.g + 0.28 * raw.b;
  float lumBlur = 0.25 * (
    sampleLuminance(uv + vec2(off.x, 0.0)) +
    sampleLuminance(uv - vec2(off.x, 0.0)) +
    sampleLuminance(uv + vec2(0.0, off.y)) +
    sampleLuminance(uv - vec2(0.0, off.y))
  );
  float highFreqDetail = lumCenter - lumBlur;

  // Normalized ambient water chromaticity for adaptive white-balance neutralization
  float wLum = max(0.18 * u_waterRgb.r + 0.54 * u_waterRgb.g + 0.28 * u_waterRgb.b, 0.12);
  vec3 waterCast = clamp(u_waterRgb / wLum, vec3(0.22, 0.65, 0.75), vec3(0.95, 1.45, 1.65));

  // =========================================================================
  // 1. AMBIENT WATER LAYER (自适应透亮水体：正常亮图保持深邃质感，仅对偏暗原片自动防死黑)
  // =========================================================================
  vec3 water = raw;
  vec3 veil = u_waterRgb * 0.15 * u_dehaze;
  water = max(vec3(0.0), (water - veil) / max(vec3(0.26), 1.0 - veil));
  water = pow(clamp(water, 0.0, 1.0), vec3(1.0 + 0.22 * u_dehaze));

  float targetGreen = mix(water.g, water.b * 0.75, clamp(u_oceanHue * 0.70, 0.0, 1.0));
  float targetRed = water.r * mix(1.0, 0.70, clamp(u_oceanHue * 0.62, 0.0, 1.0));
  float targetBlue = water.b * mix(1.0, 1.05, clamp(u_oceanHue * 0.50, 0.0, 1.0));
  water = vec3(targetRed, targetGreen, targetBlue);

  // Adaptive dark-photo protection ONLY kicks in when raw photo is genuinely dark (sceneLuma < 0.34)!
  float darkProtect = smoothstep(0.14, 0.34, min(u_sceneLuma, wLum));
  float effectiveEv = u_ambientEv < 0.0 ? u_ambientEv * mix(0.45, 1.0, darkProtect) : u_ambientEv;
  float shutterGain = exp2(effectiveEv);
  float verticalDepth = mix(1.0, mix(0.98, 0.42, smoothstep(0.06, 0.98, uv.y)), clamp(u_abyssalGradient, 0.0, 1.25));
  water = water * shutterGain * verticalDepth;
  // Subtle translucent midtone clarity only on dark scenes
  water = water * mix(1.08, 1.00, darkProtect);

  // Natural Subject-First Visual Hierarchy Multipliers (主角最抓眼但绝不过曝发白!)
  float diverHeroBoost  = (u_heroMode == 0) ? 1.08 : 1.00;
  float marineHeroBoost = (u_heroMode == 1) ? 1.10 : (u_heroMode == 0 ? 0.86 : 1.00);
  float reefHeroBoost   = (u_heroMode == 2) ? 1.14 : (u_heroMode == 0 ? 0.94 : 1.02);

  // =========================================================================
  // 2. BARE SKIN LAYER (人物裸露皮肤：立体古铜高光柔和不惨白，暗原片自动温和提亮)
  // =========================================================================
  float cleanSkinLum = max(0.0, lumCenter - 0.13 * wLum * u_dehaze) / max(0.32, 1.0 - 0.13 * wLum * u_dehaze);
  // Rich sculpted bronze contrast on normal/bright photos, gentle shadow lift on genuinely dark photos
  float skinGamma = mix(1.05, 1.28, darkProtect) + 0.38 * u_skinContrast;
  float sculptedLum = pow(clamp(cleanSkinLum, 0.0, 1.0), skinGamma);
  sculptedLum = clamp(sculptedLum * 0.82 + 0.18 * smoothstep(0.22, 0.95, cleanSkinLum), 0.0, 1.0);
  sculptedLum = clamp(sculptedLum + highFreqDetail * (0.44 + 0.30 * u_skinContrast), 0.0, 1.0);
  // Smooth filmic highlight rolloff so sunlit shoulders & forearms NEVER blow out to chalky white!
  sculptedLum = sculptedLum / (1.0 + 0.28 * sculptedLum);

  float residualWarmth = clamp((raw.r / max(lumCenter, 0.08)) - 0.22, -0.06, 0.20);
  vec3 fairTone = vec3(1.12, 0.94, 0.87);
  vec3 shadowBronze = vec3(1.25, 0.88, 0.76);
  vec3 highlightBronze = vec3(1.13, 0.95, 0.89);
  vec3 bronzeTone = mix(shadowBronze, highlightBronze, smoothstep(0.20, 0.68, sculptedLum));
  vec3 skinTint = mix(fairTone, bronzeTone, clamp(u_skinWarmth * 0.84, 0.0, 1.25));
  skinTint.r += residualWarmth * 0.16;

  float skinExposure = mix(0.84, 0.72, clamp(-effectiveEv * 0.45, 0.0, 1.0)) * diverHeroBoost;
  vec3 strobeSkin = sculptedLum * skinTint * skinExposure * (0.56 + 0.44 * u_skinStrobe);
  vec3 skinFinal = mix(water, strobeSkin, clamp(u_skinStrobe, 0.0, 1.0));

  // =========================================================================
  // 3. ANY-COLOR WETSUIT & DIVE GEAR LAYER (兼容黑/白/银/彩任意色潜服与脚蹼，高光绝不偏橙!)
  // =========================================================================
  float suitHaze = 0.18 * wLum * u_dehaze;
  vec3 dehazedSuit = max(vec3(0.0), (raw - veil * 1.15) / max(vec3(0.28), 1.0 - veil * 1.15));
  float suitLum = max(0.0, lumCenter - suitHaze) / max(0.28, 1.0 - suitHaze);

  float darkSuitToe = pow(clamp(suitLum, 0.0, 1.0), 1.45 + 0.35 * u_suitRestore);
  float brightSuitCurve = pow(clamp(suitLum, 0.0, 1.0), 0.98);
  float isBrightSuit = smoothstep(wLum * 0.75, wLum * 1.30, lumCenter);
  float balancedSuitLum = mix(darkSuitToe * 0.52, brightSuitCurve * 0.90, isBrightSuit);
  balancedSuitLum = clamp(balancedSuitLum + highFreqDetail * 0.48, 0.012, 1.08);

  vec3 rawChroma = dehazedSuit / max(0.299 * dehazedSuit.r + 0.587 * dehazedSuit.g + 0.114 * dehazedSuit.b, 0.06);
  vec3 gentleWb = vec3(rawChroma.r * 1.28, rawChroma.g * 0.94, rawChroma.b * 0.96);
  float gNorm = max(0.299 * gentleWb.r + 0.587 * gentleWb.g + 0.114 * gentleWb.b, 0.08);
  gentleWb /= gNorm;

  vec3 neutralSheen = mix(vec3(0.80, 0.93, 1.06), vec3(0.95, 0.98, 1.03), isBrightSuit);
  float nonSpec = 1.0 - smoothstep(0.68, 0.90, lumCenter);
  float warmDye = smoothstep(0.35, 0.85, raw.r / max(raw.g, 0.08)) * nonSpec;
  vec3 finalSuitChroma = mix(neutralSheen, clamp(gentleWb, 0.45, 1.45), warmDye * 0.80);

  float suitExposure = 0.94 * mix(1.0, diverHeroBoost, isBrightSuit * 0.65);
  vec3 restoredSuit = balancedSuitLum * finalSuitChroma * suitExposure;
  vec3 suitFinal = mix(water, restoredSuit, clamp(u_suitRestore, 0.0, 1.0));

  // =========================================================================
  // 4. MARINE LIFE LAYER (海洋生物独立层：像素级缝隙保蓝水 + 独立闪光银鳞金属反光 + 暖色生物保护)
  // =========================================================================
  float marineNear = pow(clamp(depthProx * 1.15, 0.0, 1.0), u_depthFalloff * 0.68);
  vec3 marineDehazed = max(vec3(0.0), (raw - veil * 1.10) / max(vec3(0.25), 1.0 - veil * 1.10));
  float marineLum = 0.18 * marineDehazed.r + 0.54 * marineDehazed.g + 0.28 * marineDehazed.b;
  // Crisp micro-contrast on fish scales, fins & eyes
  float crispLum = clamp(marineLum + highFreqDetail * (0.95 * u_rockClarity + 0.70 * u_marineClarity), 0.0, 1.0);

  // Per-pixel Fish Body vs Inter-Fish Open Blue Water separator:
  // Bright sunlit cyan water has strong cyan excess ((G+B)/2 - R > 0.28) -> MUST stay pure sunlit blue!
  // Real metallic silver fish flanks are more neutral/achromatic OR have crisp scale/body edge detail.
  vec3 rawChromaNorm = raw / max(lumCenter, 0.06);
  float waterChromaDist = length(rawChromaNorm - waterCast);
  float cyanExcess = 0.5 * (raw.g + raw.b) - raw.r;
  float nonCyanWater = 1.0 - smoothstep(0.18, 0.34, cyanExcess);
  float neutralLift = smoothstep(0.12, 0.36, waterChromaDist) * (0.35 + 0.65 * nonCyanWater);
  float scaleEdge = smoothstep(0.012, 0.045, abs(highFreqDetail));
  float brightFlank = smoothstep(wLum * 0.85, wLum * 1.38, lumCenter) * nonCyanWater;
  // Suppress murky dark water shadows (< 16% lum) so dark inter-fish water never gets muddy grey stains
  float nonDarkWater = smoothstep(0.10, 0.26, marineLum);
  float fishBodyWeight = clamp(max(neutralLift, max(brightFlank * 0.92, scaleEdge * 0.78)), 0.0, 1.0) * nonDarkWater;

  // Warm-colored biological recovery (turtles, orange anthias, clownfish — never tint silver highlights pink!)
  vec3 mRel = marineDehazed / max(lumCenter, 0.06);
  float nonBlown = 1.0 - smoothstep(0.68, 0.90, lumCenter);
  vec3 marineTrueColor = pow(crispLum, 1.08) * vec3(
    mix(mRel.r, clamp(mRel.r / max(waterCast.r, 0.48), 0.45, 1.42), 0.58 * clamp(u_marineClarity, 0.0, 1.2) * nonBlown),
    mix(mRel.g, mRel.g / max(waterCast.g, 0.84), 0.52 * clamp(u_marineClarity, 0.0, 1.2)),
    mix(mRel.b, mRel.b * 0.96, 0.45 * clamp(u_marineClarity, 0.0, 1.2))
  );

  // Strobe-lit Platinum-Silver Metallic Fish Sheen (modeled after real underwater strobe jackfish):
  // Independent of ambient shutter darkening -> fast shutter darkens water while strobe makes silver flanks GLEAM!
  float warmSpecies = smoothstep(0.52, 0.88, raw.r / max(raw.g, 0.08)) * nonBlown;
  float silverWeight = clamp(u_marineSilver * 0.88, 0.0, 1.0) * (1.0 - warmSpecies * 0.85);
  // High-contrast metallic S-curve: crisp dark dorsal/eye shadows + bright gleaming platinum-silver flanks
  float sCurve = smoothstep(0.12, 0.92, crispLum);
  float silverCore = mix(pow(crispLum, 1.15) * 0.92, sCurve * 1.18, 0.55);
  float specularGlint = pow(smoothstep(0.30, 0.85, crispLum), 1.35) * (0.26 + 0.24 * clamp(u_marineSilver, 0.0, 1.4));
  float silverLum = clamp(silverCore + specularGlint + highFreqDetail * (0.95 * u_marineSilver), 0.0, 1.28);
  // Crisp cool-platinum silver tint (clean steel-blue shadows -> bright neutral-silver specular highlights, zero murky green!)
  vec3 silverTint = mix(vec3(0.58, 0.78, 0.94), vec3(0.97, 0.99, 1.03), smoothstep(0.22, 0.68, crispLum));
  vec3 silverMetallic = silverLum * silverTint;

  // Keep true biological color or silver metallic ONLY on actual fish bodies; apply Hero hierarchy multiplier!
  vec3 litMarine = mix(marineTrueColor * 0.98, silverMetallic, silverWeight) * marineHeroBoost;
  vec3 perPixelMarine = mix(water, litMarine, fishBodyWeight);
  // Distant background fish smoothly blend into deep sapphire ocean ambient blue
  vec3 marineDepthBlended = mix(water, perPixelMarine, clamp(marineNear * 0.78 + 0.22, 0.0, 1.0));
  vec3 marineFinal = mix(water, marineDepthBlended, clamp(u_marineClarity, 0.0, 1.0));

  // =========================================================================
  // 5. REEF / CLIFF / CORAL LAYER (礁石珊瑚地形辅灯 + 距离衰减)
  // =========================================================================
  float nearWeight = pow(clamp(depthProx * 1.12, 0.0, 1.0), u_depthFalloff);
  float rockLum = max(0.0, lumCenter - 0.15 * u_dehaze) / max(0.3, 1.0 - 0.15 * u_dehaze);
  rockLum = pow(clamp(rockLum, 0.0, 1.0), 1.38 + 0.25 * u_dehaze);
  rockLum = clamp(rockLum + highFreqDetail * (1.25 * u_rockClarity), 0.0, 1.0);

  float rockExposure = mix(0.78, 0.62, clamp(-effectiveEv * 0.55, 0.0, 1.0)) * reefHeroBoost;
  vec3 neutralStone = rockLum * rockExposure * vec3(0.84, 0.96, 1.05);

  vec3 normChroma = raw / max(lumCenter, 0.06);
  vec3 coralRestored = rockLum * rockExposure * vec3(
    clamp(normChroma.r * 2.65 + 0.32, 0.4, 1.65),
    clamp(normChroma.g * 0.92, 0.4, 1.25),
    clamp(normChroma.b * 0.84, 0.4, 1.20)
  );

  vec3 litReef;
  if (u_reefVibrance >= 0.0) {
    litReef = mix(neutralStone, coralRestored, clamp(u_reefVibrance, 0.0, 1.35));
  } else {
    float gray = dot(neutralStone, vec3(0.299, 0.587, 0.114));
    litReef = mix(neutralStone, vec3(gray) * vec3(0.88, 0.98, 1.08), clamp(-u_reefVibrance * 1.4, 0.0, 0.85));
  }

  vec3 deepAmbientRock = mix(water * 0.88, neutralStone * vec3(0.62, 0.90, 1.18), 0.48);
  vec3 reefTarget = mix(deepAmbientRock, litReef, clamp(nearWeight * 0.72 + 0.28, 0.0, 1.0));
  vec3 reefFinal = mix(water, reefTarget, clamp(u_reefNeutralize, 0.0, 1.0));

  // =========================================================================
  // 6. COMPOSITE ALL 5 SEMANTIC LAYERS + VOLUMETRIC GOD RAYS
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
    // Soft highlight-protected volumetric screen blend
    composite += tyndall * (1.0 - clamp(composite, 0.0, 1.0) * 0.48);
  }

  composite = composite / (1.0 + 0.12 * composite);
  return clamp(composite, 0.0, 1.0);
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
  private autoHero: 'diver' | 'marine' | 'reef' | 'water' = 'diver';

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
    autoHero?: string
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

    const set1f = (name: string, val: number) => gl.uniform1f(gl.getUniformLocation(this.program, name), val);
    const set1i = (name: string, val: number) => gl.uniform1i(gl.getUniformLocation(this.program, name), val);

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
    gl.uniform2f(gl.getUniformLocation(this.program, 'u_texelSize'), 1.0 / this.imgWidth, 1.0 / this.imgHeight);
    gl.uniform3f(
      gl.getUniformLocation(this.program, 'u_waterRgb'),
      this.waterRgb[0],
      this.waterRgb[1],
      this.waterRgb[2]
    );
    set1f('u_sceneLuma', this.sceneLuma);
    const resolvedHero: string = params.heroFocus === 'auto' ? this.autoHero : params.heroFocus;
    const heroMap: Record<string, number> = { diver: 0, marine: 1, reef: 2, water: 3 };
    set1i('u_heroMode', heroMap[resolvedHero] ?? 3);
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
      gl.getUniformLocation(this.program, 'u_sunOrigin'),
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
