export interface GradingParams {
  // 1. Subject Key Strobe (人物主灯与潜服)
  skinStrobe: number;      // 0..1.5: 主灯补光强度
  skinWarmth: number;      // 0..1.5: 肤色色温 (清透蜜桃 -> 阳光古铜)
  skinContrast: number;    // 0..1.5: 肌肉光影立体反差
  wetsuitCrush: number;    // 0..1.5: 潜服压黑去灰雾

  // 2. Foreground Reef Fill & Falloff (礁石/珊瑚辅灯与衰减)
  reefNeutralize: number;  // 0..1.5: 礁石去青绿偏色
  reefVibrance: number;    // -0.5..1.5: 岩石冷峻灰(-) <-> 珊瑚绚丽色彩(+)
  rockClarity: number;     // 0..1.5: 礁石微反差质感
  depthFalloff: number;    // 0.2..2.5: 闪光灯距离平方衰减率 (越大则远处越融于深海)

  // 3. Ambient Water Shutter (环境光快门与净水)
  ambientEv: number;       // -2.0..0.5: 环境快门曝光压暗 (EV)
  oceanHue: number;        // 0..1.5: 海水色相 (浅海青绿 -> 深海宝石蓝)
  abyssalGradient: number; // 0..1.5: 深水暗调渐晕
  dehaze: number;          // 0..1.5: 净水去散射雾感

  // 4. Underwater Atmospheric Lighting (水下体积追光)
  sunbeams: number;        // 0..1.5: 虚拟水面丁达尔光束强度
  sunAngle: number;        // -0.45..0.45: 光束入射角度
}

export interface PresetItem {
  id: string;
  name: string;
  subtitle: string;
  badge: string;
  params: GradingParams;
}

export const PRESETS: PresetItem[] = [
  {
    id: 'cinematic_freedive',
    name: '巴厘岛暗调大片',
    subtitle: '致敬样片原修风格：深海幽蓝 + 古铜肤色 + 冷峻岩石',
    badge: '自由潜首选',
    params: {
      skinStrobe: 1.02,
      skinWarmth: 0.92,
      skinContrast: 0.82,
      wetsuitCrush: 1.05,
      reefNeutralize: 1.05,
      reefVibrance: -0.15,
      rockClarity: 0.78,
      depthFalloff: 1.15,
      ambientEv: -0.78,
      oceanHue: 0.95,
      abyssalGradient: 0.88,
      dehaze: 0.75,
      sunbeams: 0.22,
      sunAngle: -0.12,
    },
  },
  {
    id: 'dual_strobe_5500k',
    name: '双闪光灯标准布光',
    subtitle: '模拟双灯 5500K 近景补光 + 快门压暗皇家蓝背景',
    badge: '闪光灯质感',
    params: {
      skinStrobe: 1.15,
      skinWarmth: 0.78,
      skinContrast: 0.65,
      wetsuitCrush: 0.90,
      reefNeutralize: 0.95,
      reefVibrance: 0.45,
      rockClarity: 0.65,
      depthFalloff: 1.45,
      ambientEv: -0.55,
      oceanHue: 0.82,
      abyssalGradient: 0.55,
      dehaze: 0.68,
      sunbeams: 0.08,
      sunAngle: -0.08,
    },
  },
  {
    id: 'true_coral_reef',
    name: '红海多彩珊瑚礁',
    subtitle: '水肺生态模式：唤醒前景珊瑚暖色，海水保持清透玻璃海',
    badge: '水肺生态',
    params: {
      skinStrobe: 0.95,
      skinWarmth: 0.68,
      skinContrast: 0.48,
      wetsuitCrush: 0.65,
      reefNeutralize: 0.92,
      reefVibrance: 1.15,
      rockClarity: 0.60,
      depthFalloff: 0.85,
      ambientEv: -0.18,
      oceanHue: 0.45,
      abyssalGradient: 0.25,
      dehaze: 0.82,
      sunbeams: 0.15,
      sunAngle: 0.05,
    },
  },
  {
    id: 'cenote_godrays',
    name: '墨西哥洞潜追光',
    subtitle: '幽暗深邃水体 + 带真实悬崖/人体遮挡的丁达尔体积光柱',
    badge: '氛围追光',
    params: {
      skinStrobe: 1.05,
      skinWarmth: 0.85,
      skinContrast: 0.92,
      wetsuitCrush: 1.12,
      reefNeutralize: 0.90,
      reefVibrance: -0.22,
      rockClarity: 0.88,
      depthFalloff: 1.30,
      ambientEv: -0.95,
      oceanHue: 0.62,
      abyssalGradient: 1.05,
      dehaze: 0.88,
      sunbeams: 0.95,
      sunAngle: -0.18,
    },
  },
];
