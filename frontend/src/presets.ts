export type HeroFocus = 'auto' | 'diver' | 'marine' | 'reef';

export type TyndallStyle =
  | 'deep_soft'
  | 'radial_burst'
  | 'cenote_curtain'
  | 'spotlight_cone'
  | 'tropical_warm';

export interface TyndallStyleMeta {
  id: TyndallStyle;
  name: string;
  tag: string;
  desc: string;
  defaults: {
    sunbeams: number;
    sunAngle: number;
    sunOriginX: number;
    sunOriginY: number;
    sunSpread: number;
    sunWarmth: number;
  };
}

export const TYNDALL_STYLES: TyndallStyleMeta[] = [
  {
    id: 'radial_burst',
    name: '缝隙放射光',
    tag: '鱼群/洞口',
    desc: '强光源从鱼群缝隙或洞口向四周放射爆裂，带真实剪影遮挡',
    defaults: {
      sunbeams: 0.92,
      sunAngle: 0.12,
      sunOriginX: 0.34,
      sunOriginY: 0.34,
      sunSpread: 0.85,
      sunWarmth: 0.12,
    },
  },
  {
    id: 'cenote_curtain',
    name: '天坑垂直光瀑',
    tag: '洞潜必选',
    desc: '丝绸般柔和流动的垂直深蓝光幕，墨西哥天然井质感',
    defaults: {
      sunbeams: 0.90,
      sunAngle: 0.0,
      sunOriginX: 0.50,
      sunOriginY: -0.14,
      sunSpread: 0.78,
      sunWarmth: 0.05,
    },
  },
  {
    id: 'spotlight_cone',
    name: '手电/潜艇聚光',
    tag: '沉船/夜潜',
    desc: '高指向性锥形体积光束，支持从画外射入还原潜艇/手电探照',
    defaults: {
      sunbeams: 1.00,
      sunAngle: 0.42,
      sunOriginX: -0.06,
      sunOriginY: 0.14,
      sunSpread: 0.42,
      sunWarmth: 0.08,
    },
  },
  {
    id: 'tropical_warm',
    name: '浅滩暖金阳光',
    tag: '珊瑚礁',
    desc: '带水面波纹折射的暖金色阳光柱，浅水珊瑚生态氛围',
    defaults: {
      sunbeams: 0.78,
      sunAngle: -0.10,
      sunOriginX: 0.68,
      sunOriginY: -0.18,
      sunSpread: 0.92,
      sunWarmth: 0.85,
    },
  },
  {
    id: 'deep_soft',
    name: '深海柔和光柱',
    tag: '暗调电影',
    desc: '穿透鱼群与水层的宽幅柔边深蓝光束，克制自然不抢主体',
    defaults: {
      sunbeams: 0.52,
      sunAngle: -0.16,
      sunOriginX: 0.54,
      sunOriginY: -0.22,
      sunSpread: 0.90,
      sunWarmth: 0.10,
    },
  },
];

export interface GradingParams {
  // 0. Subject-First Visual Hierarchy (视觉主角最亮原则)
  heroFocus: HeroFocus;    // 'auto' | 'diver' | 'marine' | 'reef'

  // 1. Subject Key Strobe (人物主灯与任意色潜服/潜具)
  skinStrobe: number;      // 0..1.5: 裸露皮肤主灯补光强度
  skinWarmth: number;      // 0..1.5: 肤色色温 (清透白皙 -> 阳光古铜)
  skinContrast: number;    // 0..1.5: 皮肤光影立体反差
  suitRestore: number;     // 0..1.5: 潜服/潜具去水色原色还原 (兼容黑白银彩任意潜服与脚蹼)

  // 2. Marine Life & Foreground Reef (海洋生物 + 礁石地形辅灯与衰减)
  marineClarity: number;   // 0..1.5: 海洋生物清透度与色彩还原 (鲸/鲨/龟/鱼群)
  marineSilver: number;    // 0..1.5: 银色鱼群金属鳞片反光质感 (杰克鱼/沙丁鱼/鲹鱼)
  reefNeutralize: number;  // 0..1.5: 礁石去青绿偏色
  reefVibrance: number;    // -0.5..1.5: 岩石冷峻灰(-) <-> 珊瑚绚丽色彩(+)
  rockClarity: number;     // 0..1.5: 礁石与生物微反差质感
  depthFalloff: number;    // 0.2..2.5: 闪光灯距离平方衰减率 (越大则远处越融于深海)

  // 3. Ambient Water Shutter (环境光快门与净水)
  ambientEv: number;       // -2.0..0.5: 环境快门曝光压暗 (EV)
  oceanHue: number;        // 0..1.5: 海水色相 (浅海青绿 -> 深海宝石蓝)
  abyssalGradient: number; // 0..1.5: 深水暗调渐晕
  dehaze: number;          // 0..1.5: 净水去散射雾感

  // 4. Underwater Volumetric Tyndall Engine (五种风格体积丁达尔光束)
  sunStyle: TyndallStyle;  // 丁达尔光学风格
  sunbeams: number;        // 0..1.5: 光束强度
  sunAngle: number;        // -1.0..1.0: 光束入射/指向角度
  sunOriginX: number;      // 0..1: 光源锚点 X (支持画布直接拖拽)
  sunOriginY: number;      // 0..1: 光源锚点 Y (支持画布直接拖拽)
  sunSpread: number;       // 0.15..1.5: 光束扩散宽度 / 光瀑范围
  sunWarmth: number;       // 0..1.0: 光色冷暖 (深海青蓝 <-> 浅滩暖金)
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
    id: 'crystal_natural',
    name: '清澈玻璃海（推荐）',
    subtitle: '自适应黑白场净水 + 通透宝石蓝 + 立体主角塑光 + 自然原色',
    badge: '智能首选',
    params: {
      heroFocus: 'auto',
      skinStrobe: 1.05,
      skinWarmth: 0.76,
      skinContrast: 0.65,
      suitRestore: 0.96,
      marineClarity: 1.08,
      marineSilver: 0.78,
      reefNeutralize: 0.95,
      reefVibrance: 0.72,
      rockClarity: 0.76,
      depthFalloff: 0.92,
      ambientEv: -0.08,
      oceanHue: 0.66,
      abyssalGradient: 0.34,
      dehaze: 0.72,
      sunStyle: 'deep_soft',
      sunbeams: 0.14,
      sunAngle: -0.10,
      sunOriginX: 0.52,
      sunOriginY: -0.22,
      sunSpread: 0.92,
      sunWarmth: 0.18,
    },
  },
  {
    id: 'cinematic_freedive',
    name: 'Martin Zapanta 宏大深蓝',
    subtitle: '专攻大背景小人物：低饱和冷峻悬崖 + 顶亮底深深海渐变 + 真实水色融合古铜肤色',
    badge: '大场景首选',
    params: {
      heroFocus: 'auto',
      skinStrobe: 0.96,
      skinWarmth: 0.86,
      skinContrast: 0.72,
      suitRestore: 1.00,
      marineClarity: 1.00,
      marineSilver: 0.85,
      reefNeutralize: 1.05,
      reefVibrance: -0.42,
      rockClarity: 0.85,
      depthFalloff: 1.15,
      ambientEv: -0.78,
      oceanHue: 0.82,
      abyssalGradient: 0.92,
      dehaze: 0.74,
      sunStyle: 'deep_soft',
      sunbeams: 0.18,
      sunAngle: -0.04,
      sunOriginX: 0.48,
      sunOriginY: -0.22,
      sunSpread: 0.65,
      sunWarmth: 0.08,
    },
  },
  {
    id: 'jackfish_storm',
    name: '杰克鱼风暴 · 铬银暖礁',
    subtitle: '近景高光铬银金属鱼群 + 远景深蓝剪影衰减 + 前景珊瑚暖色冷暖碰撞',
    badge: '杰克鱼群',
    params: {
      heroFocus: 'auto',
      skinStrobe: 1.00,
      skinWarmth: 0.78,
      skinContrast: 0.62,
      suitRestore: 0.95,
      marineClarity: 1.12,
      marineSilver: 1.15,
      reefNeutralize: 0.95,
      reefVibrance: 0.92,
      rockClarity: 0.80,
      depthFalloff: 1.05,
      ambientEv: -0.22,
      oceanHue: 0.82,
      abyssalGradient: 0.44,
      dehaze: 0.78,
      sunStyle: 'deep_soft',
      sunbeams: 0.10,
      sunAngle: -0.10,
      sunOriginX: 0.50,
      sunOriginY: -0.22,
      sunSpread: 0.90,
      sunWarmth: 0.12,
    },
  },
  {
    id: 'sardine_baitball',
    name: '沙丁鱼风暴 · 电光银幕',
    subtitle: '迎光碎银鳞片星芒 + 背光深靛蓝鱼墙体量 + 鱼群边缘丁达尔透射光',
    badge: '沙丁鱼群',
    params: {
      heroFocus: 'auto',
      skinStrobe: 0.95,
      skinWarmth: 0.76,
      skinContrast: 0.65,
      suitRestore: 0.95,
      marineClarity: 1.05,
      marineSilver: 1.12,
      reefNeutralize: 0.85,
      reefVibrance: -0.25,
      rockClarity: 0.60,
      depthFalloff: 1.00,
      ambientEv: -0.28,
      oceanHue: 0.78,
      abyssalGradient: 0.52,
      dehaze: 0.72,
      sunStyle: 'radial_burst',
      sunbeams: 0.22,
      sunAngle: -0.06,
      sunOriginX: 0.36,
      sunOriginY: 0.28,
      sunSpread: 0.85,
      sunWarmth: 0.08,
    },
  },
  {
    id: 'pelagic_giant',
    name: '深蓝巨物同框',
    subtitle: '专为鲸豚/鲨鱼/鱼群优化：生物立体清透，尾鳍自然隐入深蓝',
    badge: '鲸鲨巨物',
    params: {
      heroFocus: 'auto',
      skinStrobe: 1.02,
      skinWarmth: 0.84,
      skinContrast: 0.72,
      suitRestore: 0.95,
      marineClarity: 1.15,
      marineSilver: 1.05,
      reefNeutralize: 0.90,
      reefVibrance: 0.15,
      rockClarity: 0.85,
      depthFalloff: 1.18,
      ambientEv: -0.40,
      oceanHue: 0.86,
      abyssalGradient: 0.58,
      dehaze: 0.82,
      sunStyle: 'radial_burst',
      sunbeams: 0.26,
      sunAngle: -0.08,
      sunOriginX: 0.38,
      sunOriginY: 0.12,
      sunSpread: 0.88,
      sunWarmth: 0.12,
    },
  },
  {
    id: 'true_coral_reef',
    name: '红海多彩珊瑚礁',
    subtitle: '水肺生态模式：唤醒珊瑚与鱼群鲜艳暖色，搭配浅滩暖金阳光',
    badge: '水肺生态',
    params: {
      heroFocus: 'auto',
      skinStrobe: 0.98,
      skinWarmth: 0.68,
      skinContrast: 0.48,
      suitRestore: 0.88,
      marineClarity: 1.20,
      marineSilver: 0.72,
      reefNeutralize: 0.95,
      reefVibrance: 1.15,
      rockClarity: 0.68,
      depthFalloff: 0.85,
      ambientEv: -0.16,
      oceanHue: 0.45,
      abyssalGradient: 0.22,
      dehaze: 0.82,
      sunStyle: 'tropical_warm',
      sunbeams: 0.34,
      sunAngle: -0.08,
      sunOriginX: 0.68,
      sunOriginY: -0.18,
      sunSpread: 0.92,
      sunWarmth: 0.85,
    },
  },
  {
    id: 'cenote_godrays',
    name: '墨西哥洞潜追光',
    subtitle: '通透深蓝水体 + 细密层次天坑光瀑与真实主体遮挡',
    badge: '氛围追光',
    params: {
      heroFocus: 'auto',
      skinStrobe: 1.05,
      skinWarmth: 0.86,
      skinContrast: 0.84,
      suitRestore: 1.05,
      marineClarity: 1.02,
      marineSilver: 0.88,
      reefNeutralize: 0.92,
      reefVibrance: -0.18,
      rockClarity: 0.85,
      depthFalloff: 1.22,
      ambientEv: -0.72,
      oceanHue: 0.64,
      abyssalGradient: 0.82,
      dehaze: 0.86,
      sunStyle: 'cenote_curtain',
      sunbeams: 0.85,
      sunAngle: 0.0,
      sunOriginX: 0.50,
      sunOriginY: -0.18,
      sunSpread: 0.78,
      sunWarmth: 0.05,
    },
  },
];
