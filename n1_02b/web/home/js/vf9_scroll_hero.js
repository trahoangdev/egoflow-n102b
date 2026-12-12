/**
 * N1-02B VinFast VF 9 Scroll-Driven Urban Street & Studio Runtime (v4 default + v3/v2/v1 preserved)
 *
 * Isolated ESM module built on locally vendored MIT Three.js (0.187.0):
 * - Default v4: loads /home/assets/vf9/vf9_urban_v4.glb + 3D urban street (CC0 ambientCG Asphalt012,
 *   bevelled curbs, sidewalks, 3D multi-bay building facades, bollards, streetlamps),
 *   scroll-driven Dry Daylight <-> Wet Rain weather, deterministic BVH nearest-hit
 *   sensor occlusion (LiDAR 360° sweep + 6 static nuScenes cameras), and urban BEV F0-F6.
 * - Preserved ?hero=v3: loads /home/assets/vf9/vf9_twilight_v3.glb + twilight studio.
 * - Preserved ?hero=v2: loads /home/assets/vf9/vf9_studio_v2.glb + bright porcelain studio.
 * - Preserved ?hero=v1: loads /home/assets/vf9/vf9_research.glb + dark studio (#090d16).
 * - Zero idle RAF when settled, offscreen, hidden, or reduced-motion.
 * - Exposes window.__vf9Hero and window.__vf9HeroDebug inspection APIs.
 */

import {
  createUrbanStreetV4,
  computeWeatherWetness,
  buildOcclusionBvh,
  computeOccludedLidarData,
  computeOccludedCameraFrustum,
} from './vf9_urban_street_v4.js';

export const PART_NAMES = Object.freeze([
  'roof_lidar',
  'front_doors',
  'rear_doors',
  'underbody',
  'wheel_FL',
  'wheel_FR',
  'wheel_RL',
  'wheel_RR',
  'door_FL',
  'door_FR',
  'door_RL',
  'door_RR',
  'body_shell',
  'scan_layer',
]);

export const REQUIRED_TRANSFORM_KEYS = Object.freeze([
  'roof_lidar',
  'front_doors',
  'rear_doors',
  'underbody',
  'wheel_FL',
  'wheel_FR',
  'wheel_RL',
  'wheel_RR',
]);

/**
 * nuScenes scene-0103 F0 sample_data -> calibrated_sensor optical +Z yaw in ego XY
 * converted to Hero (+X forward, +Y up, +Z right): dir = [cos(theta), 0, -sin(theta)].
 */
export const NUSCENES_CAMERA_CHANNELS = Object.freeze([
  Object.freeze({ channel: 'CAM_FRONT', nodeName: 'cam_front', yawDeg: 0.6, hfovDeg: 65.1, vfovDeg: 38.8 }),
  Object.freeze({ channel: 'CAM_FRONT_LEFT', nodeName: 'cam_front_left', yawDeg: 55.3, hfovDeg: 64.9, vfovDeg: 38.7 }),
  Object.freeze({ channel: 'CAM_FRONT_RIGHT', nodeName: 'cam_front_right', yawDeg: -57.6, hfovDeg: 65.0, vfovDeg: 38.7 }),
  Object.freeze({ channel: 'CAM_BACK_LEFT', nodeName: 'cam_back_left', yawDeg: 108.6, hfovDeg: 65.0, vfovDeg: 38.7 }),
  Object.freeze({ channel: 'CAM_BACK_RIGHT', nodeName: 'cam_back_right', yawDeg: -112.5, hfovDeg: 65.2, vfovDeg: 38.8 }),
  Object.freeze({ channel: 'CAM_BACK', nodeName: 'cam_back', yawDeg: 179.5, hfovDeg: 90.1, vfovDeg: 58.6 }),
]);

export function getNuScenesCameraSpec(channel) {
  const found = NUSCENES_CAMERA_CHANNELS.find((c) => c.channel === channel);
  return found || NUSCENES_CAMERA_CHANNELS[0];
}

export const BEAT_THRESHOLDS = Object.freeze([0.0, 0.18, 0.38, 0.62, 0.82]);
export const BEAT_TARGET_PROGRESS = Object.freeze([0.0, 0.28, 0.50, 0.76, 0.92]);

const CHECKPOINT_STATUS_TEXT = Object.freeze({
  0: 'F0 · Mốc đầu đã xác nhận trong hệ toàn cục (Global)',
  2: 'F2 · Đề xuất nội suy F1–F3 từ hai mốc chuẩn (nháp chờ duyệt)',
  4: 'F4 · Mốc cắt đã xác nhận — quỹ đạo F0 → F4 sẵn sàng dự báo F5–F6',
});

const BEAT_STATUS_TEXT = Object.freeze({
  0: '01 · Studio VF 9 — Khung hình chuẩn bị gán nhãn',
  1: '02 · Quét LiDAR nóc xe & 6 hướng camera cố định',
  2: '03 · Tách cụm 3D có đảo ngược — Cảm biến, điểm LiDAR & cấu trúc',
  3: '04 · Góc nhìn BEV · Xe thu thập vs Xe mục tiêu (F0–F6)',
  4: '05 · Tổng quan hệ thống N1-02B',
});

const BEAT_STATUS_TEXT_V4 = Object.freeze({
  0: '01 · Phố nắng VF 9 — Khung hình chuẩn bị gán nhãn',
  1: '02 · Quét LiDAR 360° & 6 hướng camera cố định (che khuất chuẩn xác)',
  2: '03 · Đường mưa ướt — Ca khó rà soát trong mô phỏng thời tiết',
  3: '04 · Góc nhìn BEV · Xe thu thập vs Xe mục tiêu (F0–F6)',
  4: '05 · Tổng quan hệ thống N1-02B',
});

const BLOSSOM_SVG_MARKUP = `
<svg viewBox="0 0 340 250" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M342 18 C294 34, 246 58, 198 92 C164 116, 134 132, 98 144" stroke="rgba(122, 82, 95, 0.30)" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M258 53 C244 74, 228 89, 206 105" stroke="rgba(122, 82, 95, 0.22)" stroke-width="1.4" stroke-linecap="round"/>
  <path d="M204 88 C186 76, 168 70, 148 72" stroke="rgba(122, 82, 95, 0.20)" stroke-width="1.3" stroke-linecap="round"/>
  <g transform="translate(264 48) rotate(-14)">
    <path d="M0 -11 C5 -11, 8 -5, 4 -1 C1 2, -1 2, -4 -1 C-8 -5, -5 -11, 0 -11 Z" fill="#F2CAD6"/>
    <path d="M10 -3 C12 2, 7 7, 2 4 C-1 2, -1 0, 2 -2 C5 -5, 9 -6, 10 -3 Z" fill="#F2CAD6"/>
    <path d="M6 9 C2 12, -4 9, -3 4 C-2 1, 0 0, 3 2 C6 4, 8 7, 6 9 Z" fill="#F2CAD6"/>
    <path d="M-6 9 C-8 7, -6 4, -3 2 C0 0, 2 1, 3 4 C4 9, -2 12, -6 9 Z" fill="#F2CAD6"/>
    <path d="M-10 -3 C-9 -6, -5 -5, -2 -2 C1 0, 1 2, -2 4 C-7 7, -12 2, -10 -3 Z" fill="#F2CAD6"/>
    <circle cx="0" cy="1" r="2.2" fill="#D4849E" fill-opacity="0.65"/>
  </g>
  <g transform="translate(198 91) rotate(22) scale(0.84)">
    <path d="M0 -11 C5 -11, 8 -5, 4 -1 C1 2, -1 2, -4 -1 C-8 -5, -5 -11, 0 -11 Z" fill="#F2CAD6"/>
    <path d="M10 -3 C12 2, 7 7, 2 4 C-1 2, -1 0, 2 -2 C5 -5, 9 -6, 10 -3 Z" fill="#F2CAD6"/>
    <path d="M6 9 C2 12, -4 9, -3 4 C-2 1, 0 0, 3 2 C6 4, 8 7, 6 9 Z" fill="#F2CAD6"/>
    <path d="M-6 9 C-8 7, -6 4, -3 2 C0 0, 2 1, 3 4 C4 9, -2 12, -6 9 Z" fill="#F2CAD6"/>
    <path d="M-10 -3 C-9 -6, -5 -5, -2 -2 C1 0, 1 2, -2 4 C-7 7, -12 2, -10 -3 Z" fill="#F2CAD6"/>
    <circle cx="0" cy="1" r="2.2" fill="#D4849E" fill-opacity="0.65"/>
  </g>
  <ellipse cx="146" cy="72" rx="7" ry="4.4" transform="rotate(-24 146 72)" fill="#F2CAD6" fill-opacity="0.92"/>
  <ellipse cx="304" cy="96" rx="6.5" ry="4" transform="rotate(34 304 96)" fill="#F2CAD6" fill-opacity="0.88"/>
  <ellipse cx="232" cy="134" rx="5.8" ry="3.6" transform="rotate(-18 232 134)" fill="#F2CAD6" fill-opacity="0.82"/>
</svg>`.trim();

const BLOSSOM_SVG_TWILIGHT_MARKUP = `
<svg viewBox="0 0 340 250" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M342 18 C294 34, 246 58, 198 92 C164 116, 134 132, 98 144" stroke="rgba(214, 178, 194, 0.36)" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M258 53 C244 74, 228 89, 206 105" stroke="rgba(214, 178, 194, 0.28)" stroke-width="1.4" stroke-linecap="round"/>
  <path d="M204 88 C186 76, 168 70, 148 72" stroke="rgba(214, 178, 194, 0.24)" stroke-width="1.3" stroke-linecap="round"/>
  <g transform="translate(264 48) rotate(-14)">
    <path d="M0 -11 C5 -11, 8 -5, 4 -1 C1 2, -1 2, -4 -1 C-8 -5, -5 -11, 0 -11 Z" fill="#F2CAD6"/>
    <path d="M10 -3 C12 2, 7 7, 2 4 C-1 2, -1 0, 2 -2 C5 -5, 9 -6, 10 -3 Z" fill="#F2CAD6"/>
    <path d="M6 9 C2 12, -4 9, -3 4 C-2 1, 0 0, 3 2 C6 4, 8 7, 6 9 Z" fill="#F2CAD6"/>
    <path d="M-6 9 C-8 7, -6 4, -3 2 C0 0, 2 1, 3 4 C4 9, -2 12, -6 9 Z" fill="#F2CAD6"/>
    <path d="M-10 -3 C-9 -6, -5 -5, -2 -2 C1 0, 1 2, -2 4 C-7 7, -12 2, -10 -3 Z" fill="#F2CAD6"/>
    <circle cx="0" cy="1" r="2.2" fill="#C86B85" fill-opacity="0.82"/>
  </g>
  <g transform="translate(198 91) rotate(22) scale(0.84)">
    <path d="M0 -11 C5 -11, 8 -5, 4 -1 C1 2, -1 2, -4 -1 C-8 -5, -5 -11, 0 -11 Z" fill="#F2CAD6"/>
    <path d="M10 -3 C12 2, 7 7, 2 4 C-1 2, -1 0, 2 -2 C5 -5, 9 -6, 10 -3 Z" fill="#F2CAD6"/>
    <path d="M6 9 C2 12, -4 9, -3 4 C-2 1, 0 0, 3 2 C6 4, 8 7, 6 9 Z" fill="#F2CAD6"/>
    <path d="M-6 9 C-8 7, -6 4, -3 2 C0 0, 2 1, 3 4 C4 9, -2 12, -6 9 Z" fill="#F2CAD6"/>
    <path d="M-10 -3 C-9 -6, -5 -5, -2 -2 C1 0, 1 2, -2 4 C-7 7, -12 2, -10 -3 Z" fill="#F2CAD6"/>
    <circle cx="0" cy="1" r="2.2" fill="#C86B85" fill-opacity="0.82"/>
  </g>
  <ellipse cx="146" cy="72" rx="7" ry="4.4" transform="rotate(-24 146 72)" fill="#F2CAD6" fill-opacity="0.90"/>
  <ellipse cx="304" cy="96" rx="6.5" ry="4" transform="rotate(34 304 96)" fill="#F2CAD6" fill-opacity="0.86"/>
  <ellipse cx="232" cy="134" rx="5.8" ry="3.6" transform="rotate(-18 232 134)" fill="#F2CAD6" fill-opacity="0.80"/>
</svg>`.trim();

export function clamp(value, min = 0, max = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function smoothstep(edge0, edge1, x) {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function progressToBeat(p) {
  const u = clamp(p, 0, 1);
  if (u < 0.18) return 0;
  if (u < 0.38) return 1;
  if (u < 0.62) return 2;
  if (u < 0.82) return 3;
  return 4;
}

/**
 * Compute continuous reversible explosion factor in [0, 1].
 * Strictly 0.0 for p <= 0.38 and p >= 0.70 (zero drift well before 72%).
 */
export function computeExplodeFactor(p) {
  const u = clamp(p, 0, 1);
  if (u <= 0.38 || u >= 0.70) return 0;
  if (u < 0.49) return smoothstep(0.38, 0.49, u);
  if (u <= 0.55) return 1;
  return 1 - smoothstep(0.55, 0.70, u);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function isWebGLSupported() {
  if (typeof document === 'undefined') return false;
  try {
    const testCanvas = document.createElement('canvas');
    if (!testCanvas || typeof testCanvas.getContext !== 'function') return false;
    const gl2 = testCanvas.getContext('webgl2', { failIfMajorPerformanceCaveat: false });
    if (gl2) return true;
    const gl1 =
      testCanvas.getContext('webgl', { failIfMajorPerformanceCaveat: false }) ||
      testCanvas.getContext('experimental-webgl', { failIfMajorPerformanceCaveat: false });
    return Boolean(gl1);
  } catch {
    return false;
  }
}

function percentile(values, q) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
  return Number(sorted[idx].toFixed(3));
}

function createFloorSpotlightTexture(THREE, isV2) {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, size * 0.04, size / 2, size / 2, size * 0.5);
  if (isV2) {
    grad.addColorStop(0.0, '#F3EEE9');
    grad.addColorStop(0.45, '#F5F0EB');
    grad.addColorStop(0.78, '#FAF6F2');
    grad.addColorStop(1.0, '#FCF8F5');
  } else {
    grad.addColorStop(0.0, '#182234');
    grad.addColorStop(0.28, '#101726');
    grad.addColorStop(0.62, '#0b101b');
    grad.addColorStop(1.0, '#090d16');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createFloorAlphaTexture(THREE) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, size * 0.12, size / 2, size / 2, size * 0.5);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.55, '#c8c8c8');
  grad.addColorStop(0.84, '#3a3a3a');
  grad.addColorStop(1, '#000000');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(c);
}

function createSoftShadowTexture(THREE, innerAlpha = 0.78, isV2 = false) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, size * 0.08, size / 2, size / 2, size * 0.5);
  if (isV2) {
    grad.addColorStop(0, `rgba(32, 37, 49, ${innerAlpha})`);
    grad.addColorStop(0.52, `rgba(32, 37, 49, ${innerAlpha * 0.36})`);
    grad.addColorStop(1, 'rgba(32, 37, 49, 0)');
  } else {
    grad.addColorStop(0, `rgba(2, 4, 10, ${innerAlpha})`);
    grad.addColorStop(0.52, `rgba(3, 6, 14, ${innerAlpha * 0.45})`);
    grad.addColorStop(1, 'rgba(3, 6, 14, 0)');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createTwilightDeckTexture(THREE) {
  const size = 1024;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');

  // True dark matte graphite test-ground deck (ACESFilmic renders #262B38-#1B202B -> #151922-#1D222E)
  const rad = ctx.createRadialGradient(size / 2, size / 2, size * 0.04, size / 2, size / 2, size * 0.5);
  rad.addColorStop(0.0, '#262B38');
  rad.addColorStop(0.35, '#202531');
  rad.addColorStop(0.75, '#1B202B');
  rad.addColorStop(1.0, '#171B25');
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, size, size);

  // Subtle deterministic asphalt micro-grain (zero flicker)
  ctx.fillStyle = 'rgba(255, 255, 255, 0.015)';
  for (let i = 0; i < 1800; i += 1) {
    const gx = ((i * 7919) % 1019) * (size / 1019);
    const gy = ((i * 104729) % 1013) * (size / 1013);
    ctx.fillRect(gx, gy, 1.5, 1.5);
  }

  // Calibration proving-ground lane markings (world span [-32m, +32m] across 1024px)
  const mToPx = (mx, mz) => [size * 0.5 + (mx / 64) * size, size * 0.5 + (mz / 64) * size];
  const drawLine = (x1, z1, x2, z2, stroke, width = 1.6, dash = null) => {
    const [px1, py1] = mToPx(x1, z1);
    const [px2, py2] = mToPx(x2, z2);
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(px1, py1);
    ctx.lineTo(px2, py2);
    ctx.stroke();
    ctx.restore();
  };

  // Ego lane bounds (z = +/-1.85m) & adjacent target lane outer line (z = +5.65m)
  drawLine(-26, -1.85, 26, -1.85, 'rgba(148, 163, 184, 0.14)', 1.3);
  drawLine(-26, 1.85, 26, 1.85, 'rgba(148, 163, 184, 0.16)', 1.4, [10, 9]);
  drawLine(-26, 5.65, 26, 5.65, 'rgba(148, 163, 184, 0.11)', 1.2);

  // Subtle centerline ego bay ticks every 4 m
  for (let xm = -20; xm <= 20; xm += 4) {
    drawLine(xm, -0.35, xm, 0.35, 'rgba(94, 234, 212, 0.12)', 1.1);
    drawLine(xm, -1.85, xm, -1.62, 'rgba(148, 163, 184, 0.12)', 1.1);
    drawLine(xm, 1.62, xm, 1.85, 'rgba(148, 163, 184, 0.12)', 1.1);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function createTwilightDeckAlphaTexture(THREE) {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, size * 0.24, size / 2, size / 2, size * 0.50);
  grad.addColorStop(0.0, '#ffffff');
  grad.addColorStop(0.58, '#d8d8d8');
  grad.addColorStop(0.82, '#3a3a3a');
  grad.addColorStop(0.95, '#080808');
  grad.addColorStop(1.0, '#000000');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(c);
}

function createSoftboxGradientTexture(THREE) {
  const w = 256;
  const h = 128;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, w, h);

  const gradY = ctx.createLinearGradient(0, 0, 0, h);
  gradY.addColorStop(0.0, 'rgba(255,255,255,0)');
  gradY.addColorStop(0.16, 'rgba(255,255,255,0.86)');
  gradY.addColorStop(0.50, 'rgba(255,255,255,1.0)');
  gradY.addColorStop(0.84, 'rgba(255,255,255,0.86)');
  gradY.addColorStop(1.0, 'rgba(255,255,255,0)');
  ctx.fillStyle = gradY;
  ctx.fillRect(0, 0, w, h);

  // Taper ends gently along length
  const gradX = ctx.createLinearGradient(0, 0, w, 0);
  gradX.addColorStop(0.0, 'rgba(0,0,0,1)');
  gradX.addColorStop(0.08, 'rgba(0,0,0,0)');
  gradX.addColorStop(0.92, 'rgba(0,0,0,0)');
  gradX.addColorStop(1.0, 'rgba(0,0,0,1)');
  ctx.fillStyle = gradX;
  ctx.fillRect(0, 0, w, h);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createTwilightStudioEnvScene(THREE) {
  const envScene = new THREE.Scene();
  const tempDisposables = [];

  // Inverted twilight studio dome: cool navy-slate sky & dark graphite lower hemisphere
  // with restrained warm-rose whisper strictly at the low horizon band (zero magenta hood/spoke spill!)
  const domeGeo = new THREE.SphereGeometry(36, 48, 28);
  const posAttr = domeGeo.getAttribute('position');
  const colArr = new Float32Array(posAttr.count * 3);
  const cZenith = new THREE.Color(0x0b1022);
  const cMidSky = new THREE.Color(0x161d34);
  const cHorizonCool = new THREE.Color(0x22293e);
  const cRoseWhisper = new THREE.Color(0x4a293a);
  const cGraphite = new THREE.Color(0x10141d);
  const tmpCol = new THREE.Color();

  for (let i = 0; i < posAttr.count; i += 1) {
    const ny = clamp(posAttr.getY(i) / 36, -1, 1);
    if (ny >= 0.35) {
      tmpCol.copy(cMidSky).lerp(cZenith, smoothstep(0.35, 0.92, ny));
    } else if (ny >= 0.08) {
      tmpCol.copy(cHorizonCool).lerp(cMidSky, smoothstep(0.08, 0.35, ny));
    } else if (ny >= 0.0) {
      tmpCol.copy(cRoseWhisper).lerp(cHorizonCool, smoothstep(0.0, 0.08, ny));
    } else if (ny >= -0.04) {
      tmpCol.copy(cGraphite).lerp(cRoseWhisper, smoothstep(-0.04, 0.0, ny));
    } else {
      tmpCol.copy(cGraphite);
    }
    colArr[i * 3] = tmpCol.r;
    colArr[i * 3 + 1] = tmpCol.g;
    colArr[i * 3 + 2] = tmpCol.b;
  }
  domeGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  const domeMat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    side: THREE.BackSide,
  });
  const dome = new THREE.Mesh(domeGeo, domeMat);
  envScene.add(dome);
  tempDisposables.push(domeGeo, domeMat);

  // Long neutral-white (#F4F8FB) overhead & camera-side softbox strips for clean specular ribbons
  const softboxTex = createSoftboxGradientTexture(THREE);
  tempDisposables.push(softboxTex);

  const addSoftbox = (w, h, pos, lookTarget, r, g, b) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({
      map: softboxTex,
      side: THREE.DoubleSide,
    });
    mat.color.setRGB(r, g, b);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(lookTarget[0], lookTarget[1], lookTarget[2]);
    envScene.add(mesh);
    tempDisposables.push(geo, mat);
  };

  // Primary longitudinal overhead crown softbox strip (hood crown -> windshield -> roof)
  addSoftbox(18.0, 2.8, [0.4, 7.2, -1.2], [0.4, 0.8, 0.0], 3.35, 3.40, 3.45);
  // Forward hood-crown grazing strip for crisp neutral-white Beat-0 hood reflection
  addSoftbox(11.0, 2.4, [4.6, 5.2, -2.4], [1.4, 0.9, 0.0], 2.75, 2.82, 2.88);
  // Wide camera-side (-Z) grazing fill softbox wall illuminating dark-teal doors, closed EV nose, & 21" spokes
  addSoftbox(18.0, 3.6, [1.2, 2.1, -7.8], [0.4, 0.85, 0.0], 1.85, 1.92, 2.00);
  // Lateral shoulder / beltline accent strip
  addSoftbox(14.5, 1.55, [0.2, 3.4, -5.8], [0.2, 0.85, 0.0], 2.65, 2.72, 2.78);
  // Front nose catchlight panel (EV grille, V-wing & headlamp lenses)
  addSoftbox(5.6, 1.8, [8.4, 1.65, -2.4], [1.8, 0.75, 0.0], 1.95, 2.00, 2.06);
  // Cool twilight far-side rim strip
  addSoftbox(12.0, 1.15, [-0.2, 4.0, 6.2], [0.0, 0.9, 0.0], 0.95, 1.08, 1.38);

  return {
    envScene,
    dispose() {
      for (const d of tempDisposables) {
        if (d && typeof d.dispose === 'function') d.dispose();
      }
    },
  };
}

function createLabelSprite(THREE, text, borderColor, textColor, isLightTheme = false, scaleX = 2.0) {
  const c = document.createElement('canvas');
  c.width = 340;
  c.height = 84;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);

  ctx.fillStyle = isLightTheme ? 'rgba(252, 248, 245, 0.96)' : 'rgba(11, 15, 28, 0.92)';
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(10, 12, c.width - 20, c.height - 24, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = textColor;
  ctx.font = '700 25px Inter, -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, c.width / 2, c.height / 2 + 1);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    opacity: 0,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(scaleX, scaleX * (84 / 340), 1);
  sprite.renderOrder = 20;
  return { sprite, texture: tex, material: mat };
}

function createWireframeBoxGeometry(THREE, w, h, l) {
  const hx = l * 0.5;
  const hy = h * 0.5;
  const hz = w * 0.5;
  const v = [
    [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz],
    [-hx, hy, -hz], [hx, hy, -hz], [hx, hy, hz], [-hx, hy, hz],
  ];
  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
    [1, 6], [2, 5], // +X front directional cue
  ];
  const pos = new Float32Array(edges.length * 6);
  for (let i = 0; i < edges.length; i += 1) {
    const [a, b] = edges[i];
    const o = i * 6;
    pos[o] = v[a][0];
    pos[o + 1] = v[a][1];
    pos[o + 2] = v[a][2];
    pos[o + 3] = v[b][0];
    pos[o + 4] = v[b][1];
    pos[o + 5] = v[b][2];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  return geo;
}

const CAMERA_KEYFRAMES_V4 = [
  { p: 0.00, pos: [5.20, 1.24, -4.35], target: [0.16, 0.80, 0.0], fov: 35, shift: 1.26 },
  { p: 0.18, pos: [4.85, 1.85, -4.55], target: [0.20, 0.92, 0.0], fov: 37, shift: 1.30 },
  { p: 0.28, pos: [3.25, 3.35, -6.20], target: [0.22, 1.05, 0.0], fov: 38, shift: 1.38 },
  { p: 0.38, pos: [4.35, 2.45, -5.65], target: [0.18, 0.96, 0.0], fov: 38, shift: 1.34 },
  { p: 0.50, pos: [5.10, 1.62, -4.85], target: [0.22, 0.78, 0.45], fov: 37, shift: 1.28 },
  { p: 0.62, pos: [3.85, 3.75, -5.45], target: [0.15, 0.88, 0.0], fov: 37, shift: 1.28 },
  { p: 0.76, pos: [-1.80, 26.0, -6.10], target: [0.35, 0.40, 2.05], fov: 34, shift: 1.48 },
  { p: 0.90, pos: [-2.20, 27.6, -6.40], target: [0.45, 0.40, 2.15], fov: 34, shift: 1.48 },
  { p: 1.00, pos: [-2.50, 29.0, -6.70], target: [0.55, 0.40, 2.20], fov: 34, shift: 1.48 },
];

const CAMERA_VIEW_PRESETS_V4 = Object.freeze({
  'rear-right': { pos: [-4.60, 2.15, 4.35], target: [-0.25, 0.95, 0.20], fov: 38 },
  'close-rear-right': { pos: [-3.15, 2.05, 2.95], target: [-0.15, 1.15, 0.25], fov: 40 },
  'far-rear-right': { pos: [-7.40, 3.10, 6.80], target: [0.00, 0.85, 0.20], fov: 36 },
  'rear-left': { pos: [-4.50, 2.05, -4.25], target: [-0.10, 0.95, 0.00], fov: 38 },
  'front-right': { pos: [4.80, 1.85, 4.35], target: [0.15, 0.90, 0.00], fov: 36 },
  'front-left': { pos: [5.20, 1.24, -4.35], target: [0.16, 0.80, 0.00], fov: 35 },
  'three-quarter': { pos: [3.25, 3.35, -6.20], target: [0.22, 1.05, 0.00], fov: 38 },
  'rear-three-quarter-elevated': { pos: [-5.40, 3.60, 5.20], target: [0.00, 0.85, 0.00], fov: 40 },
  'top-bev': { pos: [-1.80, 26.0, -6.10], target: [0.35, 0.40, 2.05], fov: 34 },
});

const CAMERA_KEYFRAMES_V3 = [
  { p: 0.00, pos: [6.45, 1.42, -5.55], target: [0.05, 0.80, 0.0], fov: 36, shift: 1.60 },
  { p: 0.18, pos: [5.55, 1.92, -5.05], target: [0.18, 0.92, 0.0], fov: 37, shift: 1.44 },
  { p: 0.28, pos: [3.15, 3.55, -6.55], target: [0.22, 1.12, 0.0], fov: 38, shift: 1.45 },
  { p: 0.38, pos: [4.25, 2.95, -6.05], target: [0.12, 1.04, 0.0], fov: 39, shift: 1.42 },
  { p: 0.50, pos: [5.15, 2.95, -6.35], target: [0.05, 0.92, 0.0], fov: 40, shift: 1.46 },
  { p: 0.62, pos: [3.65, 4.15, -5.55], target: [0.12, 0.88, 0.0], fov: 37, shift: 1.32 },
  { p: 0.76, pos: [-1.80, 26.0, -6.10], target: [0.35, 0.40, 2.05], fov: 34, shift: 1.48 },
  { p: 0.90, pos: [-2.20, 27.6, -6.40], target: [0.45, 0.40, 2.15], fov: 34, shift: 1.48 },
  { p: 1.00, pos: [-2.50, 29.0, -6.70], target: [0.55, 0.40, 2.20], fov: 34, shift: 1.48 },
];

const CAMERA_KEYFRAMES_V2 = [
  { p: 0.00, pos: [6.45, 1.48, -5.55], target: [0.05, 0.80, 0.0], fov: 36, shift: 1.56 },
  { p: 0.18, pos: [5.55, 1.92, -5.05], target: [0.18, 0.92, 0.0], fov: 37, shift: 1.44 },
  { p: 0.28, pos: [3.15, 3.55, -6.55], target: [0.22, 1.12, 0.0], fov: 38, shift: 1.45 },
  { p: 0.38, pos: [4.25, 2.95, -6.05], target: [0.12, 1.04, 0.0], fov: 39, shift: 1.42 },
  { p: 0.50, pos: [5.15, 2.95, -6.35], target: [0.05, 0.92, 0.0], fov: 40, shift: 1.46 },
  { p: 0.62, pos: [3.65, 4.15, -5.55], target: [0.12, 0.88, 0.0], fov: 37, shift: 1.32 },
  { p: 0.76, pos: [-1.80, 26.0, -6.10], target: [0.35, 0.40, 2.05], fov: 34, shift: 1.48 },
  { p: 0.90, pos: [-2.20, 27.6, -6.40], target: [0.45, 0.40, 2.15], fov: 34, shift: 1.48 },
  { p: 1.00, pos: [-2.50, 29.0, -6.70], target: [0.55, 0.40, 2.20], fov: 34, shift: 1.48 },
];

const CAMERA_KEYFRAMES_V1 = [
  { p: 0.00, pos: [5.45, 1.16, -4.55], target: [0.15, 0.78, 0.0], fov: 38, shift: 1.05 },
  { p: 0.18, pos: [4.70, 1.32, -3.95], target: [0.22, 0.86, 0.0], fov: 38, shift: 1.00 },
  { p: 0.28, pos: [2.10, 2.74, -5.05], target: [0.28, 1.24, 0.0], fov: 38, shift: 0.95 },
  { p: 0.38, pos: [3.55, 2.48, -5.25], target: [0.14, 1.02, 0.0], fov: 39, shift: 0.95 },
  { p: 0.50, pos: [4.55, 2.62, -5.55], target: [0.05, 0.92, 0.0], fov: 40, shift: 1.05 },
  { p: 0.62, pos: [3.20, 3.80, -4.95], target: [0.12, 0.88, 0.0], fov: 37, shift: 0.95 },
  { p: 0.76, pos: [-2.00, 24.5, -6.20], target: [0.45, 0.40, 2.10], fov: 33, shift: 1.85 },
  { p: 0.90, pos: [-2.40, 26.8, -6.50], target: [0.55, 0.40, 2.20], fov: 33, shift: 1.85 },
  { p: 1.00, pos: [-2.70, 28.5, -6.80], target: [0.65, 0.40, 2.25], fov: 33, shift: 1.85 },
];

function sampleCameraKeyframe(p, keyframes) {
  const u = clamp(p, 0, 1);
  let i = 0;
  while (i < keyframes.length - 2 && u > keyframes[i + 1].p) {
    i += 1;
  }
  const a = keyframes[i];
  const b = keyframes[Math.min(i + 1, keyframes.length - 1)];
  const span = Math.max(1e-6, b.p - a.p);
  const t = smoothstep(0, 1, clamp((u - a.p) / span, 0, 1));
  return {
    pos: [lerp(a.pos[0], b.pos[0], t), lerp(a.pos[1], b.pos[1], t), lerp(a.pos[2], b.pos[2], t)],
    target: [
      lerp(a.target[0], b.target[0], t),
      lerp(a.target[1], b.target[1], t),
      lerp(a.target[2], b.target[2], t),
    ],
    fov: lerp(a.fov, b.fov, t),
    shift: lerp(a.shift, b.shift, t),
  };
}

function formatCameraReadout(spec) {
  const sign = spec.yawDeg >= 0 ? '+' : '−';
  const absYaw = Math.abs(spec.yawDeg).toFixed(1);
  return `${spec.channel} · ${sign}${absYaw}° · HFOV ${spec.hfovDeg.toFixed(1)}°`;
}

export function mountVf9ScrollHero(options = {}) {
  const doc = typeof document !== 'undefined' ? document : null;
  const win = typeof window !== 'undefined' ? window : null;

  const queryHero = win?.location?.search ? new URLSearchParams(win.location.search).get('hero') : null;
  const rawVariant = options.heroVariant || queryHero || 'v4';
  const heroVariant =
    rawVariant === 'v1' ? 'v1' : rawVariant === 'v2' ? 'v2' : rawVariant === 'v3' ? 'v3' : 'v4';
  const isV4 = heroVariant === 'v4';
  const isV3 = heroVariant === 'v3';
  const isV2 = heroVariant === 'v2';
  const isModernStudio = isV3 || isV2;
  const hasSensorFrustum = isV4 || isV3 || isV2;

  const projectHomeEl = options.projectHomeEl || doc?.getElementById('project-home') || null;
  const trackEl = options.trackEl || options.scrollTrackEl || doc?.getElementById('vf9-scroll-track') || null;
  const stickyEl = options.stickyEl || options.stickyStageEl || doc?.getElementById('vf9-sticky-stage') || null;
  const posterLayerEl = options.posterLayerEl || doc?.getElementById('vf9-poster-layer') || null;
  const posterImgEl = options.posterImgEl || doc?.getElementById('vf9-poster-img') || null;
  const stageEl = options.stageEl || doc?.getElementById('hero-3d-stage') || null;
  const fallbackEl = options.fallbackEl || doc?.getElementById('hero-3d-fallback') || null;
  const railEl = options.railEl || options.beatRailEl || doc?.getElementById('vf9-beat-rail') || null;
  const beatEls =
    options.beatEls ||
    options.beatOverlayEls ||
    (doc ? Array.from(doc.querySelectorAll('#project-home [data-scroll-beat]')) : []);
  const frameButtonEls =
    options.frameButtonEls ||
    (doc ? Array.from(doc.querySelectorAll('#project-home [data-hero-frame]')) : []);
  const camButtonEls =
    options.camButtonEls ||
    (doc ? Array.from(doc.querySelectorAll('#project-home [data-cam-channel]')) : []);
  const sensorLayerButtonEls =
    options.sensorLayerButtonEls ||
    (doc ? Array.from(doc.querySelectorAll('#project-home [data-sensor-layer]')) : []);
  const camReadoutEl = options.camReadoutEl || doc?.getElementById('vf9-cam-readout') || null;
  const playButtonEl = options.playButtonEl || doc?.getElementById('btn-hero-toggle-play') || null;
  const statusEl = options.statusEl || doc?.getElementById('hero-stage-status') || null;
  const railButtons = railEl ? Array.from(railEl.querySelectorAll('[data-beat-index]')) : [];

  if (projectHomeEl) projectHomeEl.dataset.heroVariant = heroVariant;
  if (stickyEl) stickyEl.dataset.heroVariant = heroVariant;
  if (doc?.body) doc.body.dataset.heroVariant = heroVariant;

  const glbUrl =
    options.glbUrl ||
    (isV4
      ? '/home/assets/vf9/vf9_urban_v4.glb'
      : isV3
        ? '/home/assets/vf9/vf9_twilight_v3.glb'
        : isV2
          ? '/home/assets/vf9/vf9_studio_v2.glb'
          : '/home/assets/vf9/vf9_research.glb');
  if (posterImgEl) {
    const targetPoster = isV4
      ? 'assets/vf9/vf9_poster_v4.png'
      : isV3
        ? 'assets/vf9/vf9_poster_v3.png'
        : isV2
          ? 'assets/vf9/vf9_poster_v2.png'
          : 'assets/vf9/vf9_poster.png';
    if (!posterImgEl.getAttribute('src')?.endsWith(targetPoster)) {
      posterImgEl.setAttribute('src', targetPoster);
    }
  }

  let backdropEl = options.backdropEl || doc?.getElementById('vf9-twilight-backdrop') || null;
  if (isV4 && backdropEl) {
    backdropEl.hidden = true;
  } else if (backdropEl && isV3) {
    backdropEl.hidden = false;
  }
  if (isV3 && stickyEl && doc && !backdropEl) {
    backdropEl = doc.createElement('div');
    backdropEl.id = 'vf9-twilight-backdrop';
    backdropEl.className = 'vf9-twilight-backdrop';
    backdropEl.setAttribute('aria-hidden', 'true');
    backdropEl.innerHTML =
      '<div class="vf9-sky-plane"></div><div class="vf9-horizon-plane"></div><div class="vf9-distant-ground"></div>';
    stickyEl.insertBefore(backdropEl, stickyEl.firstChild);
  }
  const skyPlaneEl = backdropEl ? backdropEl.querySelector('.vf9-sky-plane') : null;
  const horizonPlaneEl = backdropEl ? backdropEl.querySelector('.vf9-horizon-plane') : null;
  const distantGroundEl = backdropEl ? backdropEl.querySelector('.vf9-distant-ground') : null;

  // Ensure restrained cherry blossom accent container exists inside #vf9-sticky-stage in v3/v2 (hidden in v4)
  let blossomEl = options.blossomEl || doc?.getElementById('vf9-blossom-accent') || null;
  if (isV4 && blossomEl) {
    blossomEl.hidden = true;
  } else if (isModernStudio && stickyEl && doc) {
    if (!blossomEl) {
      blossomEl = doc.createElement('div');
      blossomEl.id = 'vf9-blossom-accent';
      blossomEl.className = 'vf9-blossom-accent';
      blossomEl.setAttribute('aria-hidden', 'true');
      stickyEl.insertBefore(blossomEl, posterLayerEl || stageEl || stickyEl.firstChild);
    }
    blossomEl.hidden = false;
    const desiredMarkup = isV3 ? BLOSSOM_SVG_TWILIGHT_MARKUP : BLOSSOM_SVG_MARKUP;
    if (!blossomEl.firstElementChild || blossomEl.dataset.blossomVariant !== heroVariant) {
      blossomEl.innerHTML = desiredMarkup;
      blossomEl.dataset.blossomVariant = heroVariant;
    }
  }

  const maxDpr = Number.isFinite(options.maxDpr) ? Math.min(2, Math.max(1, options.maxDpr)) : 2;
  const motionQuery = win && typeof win.matchMedia === 'function' ? win.matchMedia('(prefers-reduced-motion: reduce)') : null;

  const state = {
    heroVariant,
    rawProgress: 0,
    progress: 0,
    activeBeat: 0,
    activeCheckpoint: 0,
    selectedCameraChannel: 'CAM_FRONT',
    sensorLayerMode: 'both',
    lidarAzimuthOverrideRad: null,
    cameraViewPreset: null,
    cameraViewPresetName: null,
    weatherOverride: null,
    wetness: 0,
    checkpointPreview: false,
    explodeFactor: 0,
    visible: projectHomeEl ? !projectHomeEl.hidden : true,
    webglSupported: isWebGLSupported(),
    glbLoaded: false,
    glbFailed: false,
    reducedMotion: Boolean(motionQuery?.matches),
    pausedOffscreen: false,
    playingCycle: false,
    disposed: false,
    sweepAngle: 0,
    renderCount: 0,
    glbBytes: 0,
    loadMs: 0,
    frameTimesMs: [],
  };

  let THREE = null;
  let renderer = null;
  let scene = null;
  let camera = null;
  let canvas = null;
  let pmremGenerator = null;
  let envRT = null;
  let vf9Root = null;

  const partNodes = new Map();
  const restTransforms = new Map();
  const partCentersRest = new Map();
  const cameraMountNodes = new Map();
  const cameraHighlightTargets = new Map(); // channel -> [{ mesh, baseMat, highlightMat }]
  const vehicleMeshes = [];
  const egoOccluders = [];
  const vehicleGlassMeshes = [];
  const cameraLensMeshes = new Set();
  const disposables = [];
  const labelAssets = [];

  let urbanStreet = null;
  let carLookMod = null;
  let carLookResult = null;
  let v4DryEnvRT = null;
  let v4WetEnvRT = null;
  let occlusionBvh = null;
  let occludedLidarData = null;
  const occludedFrustumCache = new Map(); // channel -> computeOccludedCameraFrustum result
  let v4Keyframes = CAMERA_KEYFRAMES_V4;
  let rainBurstUntilTs = 0;
  let sweepBurstUntilTs = 0;

  let lidarEmitterRest = [0.38, 1.78, 0.0];
  let leaderLineAttr = null;
  let leaderLinesObj = null;
  let partShadows = new Map();
  let mainShadowMesh = null;
  let floorDeckMat = null;
  const cutawayLabelAssets = [];

  let lidarSweepGroup = null;
  let sweepRotor = null;
  let v4FanMesh = null;
  let v4FanPosAttr = null;
  let v4BeamLine = null;
  let v4BeamPosAttr = null;
  let sweepFanMat = null;
  let sweepBeamMat = null;
  let emitterRingMesh = null;
  let emitterRingMat = null;
  let scanPointsObj = null;
  let scanPointAngles = null;
  let scanPointBaseColors = null;
  let scanPointsMat = null;

  let camFrustumGroup = null;
  let camFrustumWedgeMesh = null;
  let camFrustumWedgeMat = null;
  let camFrustumEdgesObj = null;
  let camFrustumEdgesMat = null;
  let camFootprintFillMesh = null;
  let camFootprintFillMat = null;
  let camFootprintObj = null;
  let camFootprintMat = null;
  let builtFrustumChannel = null;

  let bevGroup = null;
  let bevMaterials = [];
  let bevCheckpointMeshes = new Map();
  let bevPointMat = null;

  let singleRafId = null;
  let loopRafId = null;
  let loopPrevTs = 0;
  let resizeObserver = null;
  let intersectionObserver = null;
  let homeObserver = null;
  let initTimerId = null;
  let initRafId = null;
  let lockCheckpointStatusUntil = 0;

  // Reusable math temporaries
  let _yAxis = null;
  let _tmpQuat = null;
  let _camPos = null;
  let _camTarget = null;
  let _camForward = null;
  let _camRight = null;
  let _camUp = null;
  let _tmpVecA = null;
  let _tmpVecB = null;

  const cleanups = [];

  function setCanvasHidden(isHidden) {
    if (canvas) {
      canvas.hidden = Boolean(isHidden);
      canvas.style.display = isHidden ? 'none' : 'block';
    }
  }

  function disposeModel(root) {
    const resources = new Set();
    root?.traverse((object) => {
      if (object.geometry) resources.add(object.geometry);
      for (const material of [].concat(object.material || [])) {
        resources.add(material);
        for (const value of Object.values(material)) {
          if (value?.isTexture) resources.add(value);
        }
      }
    });
    resources.forEach((resource) => resource.dispose());
  }

  function activateFallback(reason) {
    state.glbFailed = reason !== 'webgl_unavailable';
    if (!state.webglSupported || state.glbFailed) {
      setCanvasHidden(true);
      stickyEl?.classList.remove('is-webgl-ready');
      if (fallbackEl) fallbackEl.hidden = false;
      if (posterLayerEl) posterLayerEl.hidden = false;
    }
  }

  function syncDomState() {
    const p = state.progress;
    const beat = state.activeBeat;

    if (stickyEl) {
      stickyEl.dataset.activeBeat = String(beat);
      stickyEl.dataset.scrolledPastHero = p >= 0.14 || beat > 0 ? 'true' : 'false';
      stickyEl.style.setProperty('--vf9-progress', p.toFixed(4));
    }

    if (isV3) {
      const noParallax = state.reducedMotion || Boolean(win && win.innerWidth <= 768);
      const captureDeepen = smoothstep(0.16, 0.34, p) * 0.24;
      const cutawayFall = smoothstep(0.35, 0.48, p) * (1 - smoothstep(0.58, 0.72, p));
      const bevDim = smoothstep(0.60, 0.74, p);
      const horizonOpacity = clamp(1.0 - captureDeepen - 0.80 * cutawayFall - 0.84 * bevDim, 0.14, 1.0);
      const distantOpacity = clamp(1.0 - 0.12 * smoothstep(0.16, 0.34, p) - 0.84 * cutawayFall - 0.80 * bevDim, 0.14, 1.0);
      const blossomOpacity = clamp(0.90 * (1 - smoothstep(0.28, 0.50, p) * 0.72), 0.20, 0.90);

      if (skyPlaneEl) {
        skyPlaneEl.style.transform = noParallax
          ? 'translate3d(0, 0, 0)'
          : `translate3d(0, ${(-p * 18).toFixed(2)}px, 0) scale(${(1 + p * 0.025).toFixed(4)})`;
      }
      if (horizonPlaneEl) {
        horizonPlaneEl.style.transform = noParallax
          ? 'translate3d(0, 0, 0)'
          : `translate3d(0, ${(p * 26).toFixed(2)}px, 0)`;
        horizonPlaneEl.style.opacity = horizonOpacity.toFixed(3);
      }
      if (distantGroundEl) {
        distantGroundEl.style.transform = noParallax
          ? 'translate3d(0, 0, 0)'
          : `translate3d(0, ${(p * 38).toFixed(2)}px, 0)`;
        distantGroundEl.style.opacity = distantOpacity.toFixed(3);
      }
      if (blossomEl) {
        blossomEl.style.transform = noParallax
          ? 'translate3d(0, 0, 0)'
          : `translate3d(${(p * 16).toFixed(2)}px, ${(-p * 22).toFixed(2)}px, 0)`;
        blossomEl.style.opacity = blossomOpacity.toFixed(3);
      }
    }

    for (const el of beatEls) {
      const idx = Number(el.dataset.scrollBeat);
      const active = idx === beat;
      el.classList.toggle('is-active', active);
      el.dataset.active = active ? 'true' : 'false';
      el.setAttribute('aria-hidden', active ? 'false' : 'true');
    }

    for (const btn of railButtons) {
      const idx = Number(btn.dataset.beatIndex);
      const active = idx === beat;
      btn.classList.toggle('is-active', active);
      if (active) btn.setAttribute('aria-current', 'step');
      else btn.removeAttribute('aria-current');
    }

    for (const btn of frameButtonEls) {
      const f = Number(btn.dataset.heroFrame);
      const active = f === state.activeCheckpoint;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    for (const btn of camButtonEls) {
      const ch = btn.dataset.camChannel;
      const active = ch === state.selectedCameraChannel;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    for (const btn of sensorLayerButtonEls) {
      const mode = btn.dataset.sensorLayer;
      const active = mode === state.sensorLayerMode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    if (camReadoutEl) {
      const spec = getNuScenesCameraSpec(state.selectedCameraChannel);
      camReadoutEl.textContent = isV4
        ? `${formatCameraReadout(spec)} · Nón thị trường & mặt đường không che`
        : formatCameraReadout(spec);
    }

    if (playButtonEl) {
      playButtonEl.textContent = state.playingCycle ? 'Tạm dừng' : 'Phát chuyển động';
      playButtonEl.setAttribute('aria-pressed', state.playingCycle ? 'true' : 'false');
    }

    if (statusEl && !statusEl.dataset.checkpointLocked) {
      const statusMap = isV4 ? BEAT_STATUS_TEXT_V4 : BEAT_STATUS_TEXT;
      statusEl.textContent = statusMap[beat] || statusMap[0];
    }
  }

  function recordFrameTime(ms) {
    state.frameTimesMs.push(Number(ms.toFixed(3)));
    if (state.frameTimesMs.length > 240) {
      state.frameTimesMs.shift();
    }
  }

  function renderFrameNow() {
    if (!renderer || !scene || !camera || state.disposed || !state.visible) return;
    const t0 = performance.now();
    renderer.render(scene, camera);
    const dt = performance.now() - t0;
    state.renderCount += 1;
    recordFrameTime(dt);
  }

  function stopLoopRaf() {
    if (loopRafId !== null && win) {
      win.cancelAnimationFrame(loopRafId);
      loopRafId = null;
    }
    loopPrevTs = 0;
  }

  function cancelSingleRaf() {
    if (singleRafId !== null && win) {
      win.cancelAnimationFrame(singleRafId);
      singleRafId = null;
    }
  }

  function needsContinuousLoop() {
    if (state.disposed || !state.visible || state.pausedOffscreen || state.reducedMotion) return false;
    if (doc?.hidden) return false;
    if (!state.glbLoaded || !renderer) return false;
    if (state.playingCycle) return true;
    const now = performance.now();
    // Brief localized rain streak burst while scrolling into wet Beat 2; settles to idleRafActive === false!
    if (isV4 && state.wetness > 0.15 && now < rainBurstUntilTs) return true;
    // In v4, Beat 1 LiDAR sweep runs a bounded burst when scrolling/entering Beat 1, then settles to idleRafActive === false!
    if (isV4) {
      return state.activeBeat === 1 && state.lidarAzimuthOverrideRad === null && now < sweepBurstUntilTs;
    }
    // Preserved v1/v2/v3 Beat 1 continuous LiDAR sweep — cameras NEVER spin!
    return state.activeBeat === 1 && state.lidarAzimuthOverrideRad === null;
  }

  function startLoopIfNeeded() {
    if (!needsContinuousLoop()) {
      stopLoopRaf();
      return;
    }
    if (loopRafId !== null || !win) return;

    const tick = (ts) => {
      loopRafId = null;
      if (!needsContinuousLoop()) {
        loopPrevTs = 0;
        return;
      }
      const dt = loopPrevTs > 0 ? Math.min(0.05, Math.max(0.001, (ts - loopPrevTs) / 1000)) : 0.016;
      loopPrevTs = ts;

      if (state.playingCycle) {
        const nextP = (state.progress + dt * 0.085) % 1.0;
        applyProgressInternal(nextP, { render: false });
      }
      if (state.activeBeat === 1 && state.lidarAzimuthOverrideRad === null) {
        state.sweepAngle = (state.sweepAngle + dt * 2.15) % (Math.PI * 2);
        updateLidarSweepVisual(state.progress);
      }
      if (isV4 && urbanStreet && state.wetness > 0.15 && performance.now() < rainBurstUntilTs) {
        urbanStreet.updateWeather(state.progress, {
          reducedMotion: state.reducedMotion,
          weatherOverride: state.weatherOverride,
          rainDt: dt,
        });
      }

      renderFrameNow();
      if (needsContinuousLoop()) {
        loopRafId = win.requestAnimationFrame(tick);
      } else {
        loopPrevTs = 0;
      }
    };

    loopRafId = win.requestAnimationFrame(tick);
  }

  function scheduleSingleFrame() {
    if (state.disposed || !state.visible || !renderer || doc?.hidden) return;
    if (loopRafId !== null) return;
    if (singleRafId !== null || !win) return;
    singleRafId = win.requestAnimationFrame(() => {
      singleRafId = null;
      renderFrameNow();
    });
  }

  function snapAllPartsToRest() {
    for (const [name, obj] of partNodes.entries()) {
      const rest = restTransforms.get(name);
      if (!rest) continue;
      obj.position.copy(rest.position);
      obj.quaternion.copy(rest.quaternion);
      obj.scale.copy(rest.scale);
    }
  }

  function updatePartTransforms(explode) {
    if (!vf9Root) return;
    snapAllPartsToRest();

    if (explode <= 0) {
      updateLeaderLinesAndShadows(0);
      return;
    }

    const applyOffset = (name, dx = 0, dy = 0, dz = 0, rotY = 0) => {
      const obj = partNodes.get(name);
      const rest = restTransforms.get(name);
      if (!obj || !rest) return;
      obj.position.set(rest.position.x + dx, rest.position.y + dy, rest.position.z + dz);
      if (rotY !== 0) {
        _tmpQuat.setFromAxisAngle(_yAxis, rotY);
        obj.quaternion.copy(rest.quaternion).multiply(_tmpQuat);
      }
    };

    // Entire 1-LiDAR + 6-camera roof_lidar rig lifts cohesively (+Y)
    applyOffset('roof_lidar', 0, 0.72 * explode, 0);
    const scanNode = partNodes.get('scan_layer');
    const lidarNode = partNodes.get('roof_lidar');
    if (scanNode && lidarNode && scanNode.parent !== lidarNode) {
      applyOffset('scan_layer', 0, 0.72 * explode, 0);
    }

    // Underbody drops (-Y) cleanly above floor plane
    applyOffset('underbody', 0, -0.18 * explode, 0);

    // Doors separate cleanly along controlled outward axes (-Z left / +Z right + hinge offset)
    const hasChildDoors = partNodes.has('door_FL') || partNodes.has('door_FR');
    if (hasChildDoors) {
      applyOffset('front_doors', 0, 0.08 * explode, 0);
      applyOffset('door_FL', 0.08 * explode, 0, -0.68 * explode, 0.1 * explode);
      applyOffset('door_FR', 0.08 * explode, 0, 0.68 * explode, -0.1 * explode);
    } else {
      applyOffset('front_doors', 0.08 * explode, 0.56 * explode, 0);
    }

    const hasRearChildDoors = partNodes.has('door_RL') || partNodes.has('door_RR');
    if (hasRearChildDoors) {
      applyOffset('rear_doors', -0.08 * explode, 0.08 * explode, 0);
      applyOffset('door_RL', -0.06 * explode, 0, -0.65 * explode, 0.06 * explode);
      applyOffset('door_RR', -0.06 * explode, 0, 0.65 * explode, -0.06 * explode);
    } else {
      applyOffset('rear_doors', -0.08 * explode, 0.52 * explode, 0);
    }

    // Four wheels separate symmetrically along axle normals (-Z left, +Z right)
    applyOffset('wheel_FL', 0, 0, -0.58 * explode);
    applyOffset('wheel_FR', 0, 0, 0.58 * explode);
    applyOffset('wheel_RL', 0, 0, -0.58 * explode);
    applyOffset('wheel_RR', 0, 0, 0.58 * explode);

    updateLeaderLinesAndShadows(explode);
  }

  function updateLeaderLinesAndShadows(explode) {
    if (leaderLinesObj && leaderLineAttr) {
      leaderLinesObj.visible = explode > 0.015;
      if (leaderLinesObj.visible) {
        leaderLinesObj.material.opacity = (isV3 ? 0.78 : isV2 ? 0.62 : 0.72) * explode;
        const arr = leaderLineAttr.array;
        const setSeg = (idx, x1, y1, z1, x2, y2, z2) => {
          const o = idx * 6;
          arr[o] = x1; arr[o + 1] = y1; arr[o + 2] = z1;
          arr[o + 3] = x2; arr[o + 4] = y2; arr[o + 5] = z2;
        };
        const rc = partCentersRest.get('roof_lidar') || [0.38, 1.70, 0.0];
        const wfl = partCentersRest.get('wheel_FL') || [1.59, 0.39, -0.82];
        const wfr = partCentersRest.get('wheel_FR') || [1.59, 0.39, 0.82];
        const wrl = partCentersRest.get('wheel_RL') || [-1.56, 0.39, -0.82];
        const wrr = partCentersRest.get('wheel_RR') || [-1.56, 0.39, 0.82];
        const dfl = partCentersRest.get('door_FL') || [0.42, 0.76, -0.96];
        const dfr = partCentersRest.get('door_FR') || [0.42, 0.76, 0.96];
        const drl = partCentersRest.get('door_RL') || [-0.58, 0.78, -0.96];
        const drr = partCentersRest.get('door_RR') || [-0.58, 0.78, 0.96];
        const ub = partCentersRest.get('underbody') || [0.0, 0.28, 0.0];

        setSeg(0, rc[0], rc[1], rc[2], rc[0], rc[1] + 0.72 * explode, rc[2]);
        setSeg(1, wfl[0], wfl[1], wfl[2], wfl[0], wfl[1], wfl[2] - 0.58 * explode);
        setSeg(2, wfr[0], wfr[1], wfr[2], wfr[0], wfr[1], wfr[2] + 0.58 * explode);
        setSeg(3, wrl[0], wrl[1], wrl[2], wrl[0], wrl[1], wrl[2] - 0.58 * explode);
        setSeg(4, wrr[0], wrr[1], wrr[2], wrr[0], wrr[1], wrr[2] + 0.58 * explode);
        setSeg(5, dfl[0], dfl[1], dfl[2], dfl[0] + 0.08 * explode, dfl[1] + 0.08 * explode, dfl[2] - 0.68 * explode);
        setSeg(6, dfr[0], dfr[1], dfr[2], dfr[0] + 0.08 * explode, dfr[1] + 0.08 * explode, dfr[2] + 0.68 * explode);
        setSeg(7, drl[0], drl[1], drl[2], drl[0] - 0.14 * explode, drl[1] + 0.08 * explode, drl[2] - 0.65 * explode);
        setSeg(8, drr[0], drr[1], drr[2], drr[0] - 0.14 * explode, drr[1] + 0.08 * explode, drr[2] + 0.65 * explode);
        setSeg(9, ub[0], ub[1], ub[2], ub[0], ub[1] - 0.18 * explode, ub[2]);
        leaderLineAttr.needsUpdate = true;
      }
    }

    if (mainShadowMesh) {
      mainShadowMesh.material.opacity = lerp(isV3 ? 0.70 : isV2 ? 0.34 : 0.85, isV3 ? 0.34 : isV2 ? 0.18 : 0.48, explode);
    }

    const wfl = partCentersRest.get('wheel_FL') || [1.59, 0.39, -0.88];
    const wfr = partCentersRest.get('wheel_FR') || [1.59, 0.39, 0.88];
    const wrl = partCentersRest.get('wheel_RL') || [-1.56, 0.39, -0.88];
    const wrr = partCentersRest.get('wheel_RR') || [-1.56, 0.39, 0.88];
    const wheelCoords = {
      wheel_FL: [wfl[0], wfl[2] - 0.58 * explode],
      wheel_FR: [wfr[0], wfr[2] + 0.58 * explode],
      wheel_RL: [wrl[0], wrl[2] - 0.58 * explode],
      wheel_RR: [wrr[0], wrr[2] + 0.58 * explode],
    };
    for (const [key, mesh] of partShadows.entries()) {
      const c = wheelCoords[key];
      if (!c) continue;
      mesh.visible = explode > 0.02;
      mesh.position.set(c[0], 0.004, c[1]);
      mesh.material.opacity = (isV3 ? 0.48 : isV2 ? 0.30 : 0.55) * explode;
    }

    if (cutawayLabelAssets.length > 0) {
      const lblOpacity = smoothstep(0.22, 0.62, explode);
      const rc = partCentersRest.get('roof_lidar') || [0.33, 1.78, 0.0];
      const dfl = partCentersRest.get('door_FL') || [0.42, 0.76, -0.96];
      const drl = partCentersRest.get('door_RL') || [-0.58, 0.78, -0.96];
      const ub = partCentersRest.get('underbody') || [0.0, 0.28, 0.0];
      const positions = {
        roof_lidar: [rc[0], rc[1] + 0.72 * explode + 0.42, rc[2]],
        front_doors: [dfl[0] + 0.42, dfl[1] + 0.56, dfl[2] - 0.68 * explode - 0.14],
        rear_doors: [drl[0] - 0.18, drl[1] + 0.88, drl[2] - 0.65 * explode - 0.10],
        underbody: [ub[0] - 0.15, ub[1] - 0.18 * explode - 0.18, ub[2] - 1.55],
        wheel_FR: [wfl[0] + 0.42, wfl[1] - 0.34, wfl[2] - 0.58 * explode - 0.25],
      };
      for (const item of cutawayLabelAssets) {
        item.sprite.visible = lblOpacity > 0.02;
        item.material.opacity = lblOpacity;
        const pos = positions[item.key];
        if (pos) item.sprite.position.set(pos[0], pos[1], pos[2]);
      }
    }
  }

  function updateV4OccludedFanGeometry(beamAngle) {
    if (!occludedLidarData || !v4FanPosAttr || !v4BeamPosAttr) return;
    const { nAz, fanStartDists, fanStopDists, fanStartY, fanStopY, fanValid } = occludedLidarData;
    const fanSegments = 24;
    const fanSpread = 0.22;
    const ox = lidarEmitterRest[0];
    const oy = lidarEmitterRest[1];
    const oz = lidarEmitterRest[2];

    const sampleGroundSpan = (ang) => {
      const norm = ((ang % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
      const fIdx = (norm / (Math.PI * 2)) * nAz;
      const i0 = Math.floor(fIdx) % nAz;
      const i1 = (i0 + 1) % nAz;
      if (!fanValid[i0] || !fanValid[i1]) return null;
      const frac = fIdx - Math.floor(fIdx);
      const s = lerp(fanStartDists[i0], fanStartDists[i1], frac);
      const e = lerp(fanStopDists[i0], fanStopDists[i1], frac);
      if (e <= s + 0.2) return null;
      const sy = fanStartY ? lerp(fanStartY[i0], fanStartY[i1], frac) : 0.032;
      const ey = fanStopY ? lerp(fanStopY[i0], fanStopY[i1], frac) : 0.032;
      return [s, e, sy, ey];
    };

    // Ground-level sweep wedge strictly outside ego VF 9 planform & shadow (never drapes across ego body/doors!)
    const arr = v4FanPosAttr.array;
    for (let i = 0; i < fanSegments; i += 1) {
      const a0 = beamAngle - fanSpread * 0.5 + (i / fanSegments) * fanSpread;
      const a1 = beamAngle - fanSpread * 0.5 + ((i + 1) / fanSegments) * fanSpread;
      const span0 = sampleGroundSpan(a0);
      const span1 = sampleGroundSpan(a1);
      const o = i * 18;
      if (!span0 || !span1) {
        for (let k = 0; k < 18; k += 1) arr[o + k] = 0;
        continue;
      }

      const dx0 = Math.cos(a0);
      const dz0 = -Math.sin(a0);
      const dx1 = Math.cos(a1);
      const dz1 = -Math.sin(a1);

      const ix0 = ox + dx0 * span0[0];
      const iz0 = oz + dz0 * span0[0];
      const fx0 = ox + dx0 * span0[1];
      const fz0 = oz + dz0 * span0[1];

      const ix1 = ox + dx1 * span1[0];
      const iz1 = oz + dz1 * span1[0];
      const fx1 = ox + dx1 * span1[1];
      const fz1 = oz + dz1 * span1[1];

      arr[o] = ix0; arr[o + 1] = span0[2]; arr[o + 2] = iz0;
      arr[o + 3] = fx0; arr[o + 4] = span0[3]; arr[o + 5] = fz0;
      arr[o + 6] = fx1; arr[o + 7] = span1[3]; arr[o + 8] = fz1;

      arr[o + 9] = ix0; arr[o + 10] = span0[2]; arr[o + 11] = iz0;
      arr[o + 12] = fx1; arr[o + 13] = span1[3]; arr[o + 14] = fz1;
      arr[o + 15] = ix1; arr[o + 16] = span1[2]; arr[o + 17] = iz1;
    }
    v4FanPosAttr.needsUpdate = true;

    // Compact rotating emitter tick strictly on the roof LiDAR puck (<= 0.38 m, never slicing across ego panels)
    const cdx = Math.cos(beamAngle);
    const cdz = -Math.sin(beamAngle);
    const bArr = v4BeamPosAttr.array;
    bArr[0] = ox + cdx * 0.10;
    bArr[1] = oy + 0.046;
    bArr[2] = oz + cdz * 0.10;
    bArr[3] = ox + cdx * 0.38;
    bArr[4] = oy + 0.046;
    bArr[5] = oz + cdz * 0.38;
    v4BeamPosAttr.needsUpdate = true;
  }

  function updateLidarSweepVisual(p) {
    if (!lidarSweepGroup) return;
    const scanIn = smoothstep(0.16, 0.21, p);
    const scanOut = 1 - smoothstep(0.36, 0.41, p);
    const scrollIntensity = clamp(scanIn * scanOut, 0, 1);
    const forcedVisible = isV4 && state.lidarAzimuthOverrideRad !== null;
    const intensity = forcedVisible ? Math.max(scrollIntensity, 1) : scrollIntensity;
    const layerAllowed = !isV4 || state.sensorLayerMode === 'both' || state.sensorLayerMode === 'lidar';

    lidarSweepGroup.visible = layerAllowed && intensity > 0.01;
    if (!lidarSweepGroup.visible) return;

    const activeAngle = state.lidarAzimuthOverrideRad !== null ? state.lidarAzimuthOverrideRad : state.sweepAngle;

    if (isV4 && occludedLidarData && v4FanMesh && v4BeamLine) {
      if (sweepRotor) sweepRotor.visible = false;
      v4FanMesh.visible = true;
      v4BeamLine.visible = true;
      updateV4OccludedFanGeometry(activeAngle);
    } else {
      if (v4FanMesh) v4FanMesh.visible = false;
      if (v4BeamLine) v4BeamLine.visible = false;
      if (sweepRotor) {
        sweepRotor.visible = true;
        sweepRotor.position.set(lidarEmitterRest[0], lidarEmitterRest[1], lidarEmitterRest[2]);
        sweepRotor.rotation.y = activeAngle;
      }
    }

    if (emitterRingMesh) {
      emitterRingMesh.position.set(lidarEmitterRest[0], lidarEmitterRest[1] + 0.02, lidarEmitterRest[2]);
    }
    if (sweepFanMat) sweepFanMat.opacity = (isV4 ? 0.34 : isV3 ? 0.30 : isV2 ? 0.22 : 0.28) * intensity;
    if (sweepBeamMat) sweepBeamMat.opacity = (isV4 ? 0.96 : isV3 ? 0.94 : isV2 ? 0.88 : 0.90) * intensity;
    if (emitterRingMat) emitterRingMat.opacity = (isV4 ? 0.92 : isV3 ? 0.90 : isV2 ? 0.82 : 0.85) * intensity;
    if (scanPointsMat) scanPointsMat.opacity = (isV4 ? 0.96 : isV3 ? 0.95 : isV2 ? 0.92 : 0.94) * intensity;

    // Brighten / saturate returns caught by the LiDAR sweep beam
    if (scanPointsObj && scanPointAngles && scanPointBaseColors) {
      const colorAttr = scanPointsObj.geometry.getAttribute('color');
      const arr = colorAttr.array;
      const beamDir = activeAngle;
      for (let i = 0; i < scanPointAngles.length; i += 1) {
        let diff = ((scanPointAngles[i] - beamDir) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2);
        if (diff > Math.PI) diff = Math.PI * 2 - diff;
        const pulse = Math.max(0, 1 - diff / 0.45);
        const o = i * 3;
        if (isV4 || isV3) {
          // Shift from deep teal (#14B8A6) toward luminous cyan-teal (#5EEAD4) on beam sweep
          const mix = pulse * pulse;
          arr[o] = lerp(scanPointBaseColors[o], 0.37, mix);
          arr[o + 1] = lerp(scanPointBaseColors[o + 1], 0.92, mix);
          arr[o + 2] = lerp(scanPointBaseColors[o + 2], 0.83, mix);
        } else if (isV2) {
          // Shift from deep teal (#0F766E) toward vivid teal (#0D9488) on beam sweep
          const mix = pulse * pulse;
          arr[o] = lerp(scanPointBaseColors[o], 0.05, mix);
          arr[o + 1] = lerp(scanPointBaseColors[o + 1], 0.62, mix);
          arr[o + 2] = lerp(scanPointBaseColors[o + 2], 0.56, mix);
        } else {
          const boost = 0.42 + 0.58 * pulse * pulse;
          arr[o] = scanPointBaseColors[o] * boost;
          arr[o + 1] = scanPointBaseColors[o + 1] * boost;
          arr[o + 2] = Math.min(1, scanPointBaseColors[o + 2] * (boost + 0.15 * pulse));
        }
      }
      colorAttr.needsUpdate = true;
    }
  }

  function rebuildFrustumGeometryForChannel(channel) {
    if (!THREE || !camFrustumWedgeMesh || !camFrustumEdgesObj || !camFootprintObj) return;
    const spec = getNuScenesCameraSpec(channel);

    if (isV4 && occlusionBvh) {
      let cached = occludedFrustumCache.get(spec.channel);
      if (!cached) {
        const camNode = cameraMountNodes.get(spec.channel);
        let origin = [lidarEmitterRest[0], lidarEmitterRest[1] - 0.04, lidarEmitterRest[2]];
        if (camNode) {
          camNode.updateWorldMatrix(true, false);
          camNode.getWorldPosition(_tmpVecA);
          origin = [_tmpVecA.x, _tmpVecA.y, _tmpVecA.z];
        }
        cached = computeOccludedCameraFrustum(occlusionBvh, origin, spec, {
          cols: 41,
          rows: 25,
          coneMaxD: spec.channel === 'CAM_BACK' ? 2.55 : 2.95,
          footMaxD: 18.0,
        });
        occludedFrustumCache.set(spec.channel, cached);
      }

      const newWedgeGeo = new THREE.BufferGeometry();
      newWedgeGeo.setAttribute('position', new THREE.BufferAttribute(cached.wedgeTriPos, 3));
      newWedgeGeo.computeVertexNormals();
      if (camFrustumWedgeMesh.geometry) camFrustumWedgeMesh.geometry.dispose();
      camFrustumWedgeMesh.geometry = newWedgeGeo;

      const newEdgeGeo = new THREE.BufferGeometry();
      newEdgeGeo.setAttribute('position', new THREE.BufferAttribute(cached.edgeSegPos, 3));
      if (camFrustumEdgesObj.geometry) camFrustumEdgesObj.geometry.dispose();
      camFrustumEdgesObj.geometry = newEdgeGeo;

      if (camFootprintFillMesh) {
        const newFootFillGeo = new THREE.BufferGeometry();
        newFootFillGeo.setAttribute('position', new THREE.BufferAttribute(cached.footTriPos, 3));
        if (camFootprintFillMesh.geometry) camFootprintFillMesh.geometry.dispose();
        camFootprintFillMesh.geometry = newFootFillGeo;
      }

      const newFootGeo = new THREE.BufferGeometry();
      newFootGeo.setAttribute('position', new THREE.BufferAttribute(cached.footEdgePos, 3));
      if (camFootprintObj.geometry) camFootprintObj.geometry.dispose();
      camFootprintObj.geometry = newFootGeo;

      builtFrustumChannel = spec.channel;
      return;
    }

    const halfH = ((spec.hfovDeg * Math.PI) / 180) * 0.5;
    const halfV = ((spec.vfovDeg * Math.PI) / 180) * 0.5;
    const nearD = 0.12;
    const farD = spec.channel === 'CAM_BACK' ? 1.65 : 1.85;

    const tanH = Math.tan(halfH);
    const tanV = Math.tan(halfV);
    const nw = nearD * tanH;
    const nh = nearD * tanV;
    const fw = farD * tanH;
    const fh = farD * tanV;

    // Local +X optical forward, +Y up, +Z right
    const pts = [
      [nearD, -nh, -nw], // 0: near bottom-left
      [nearD, -nh, nw],  // 1: near bottom-right
      [nearD, nh, nw],   // 2: near top-right
      [nearD, nh, -nw],  // 3: near top-left
      [farD, -fh, -fw],  // 4: far bottom-left
      [farD, -fh, fw],   // 5: far bottom-right
      [farD, fh, fw],    // 6: far top-right
      [farD, fh, -fw],   // 7: far top-left
    ];

    // Wedge side/top/bottom faces (open far end so it reads as optical cone)
    const faceIdx = [
      0, 1, 5, 0, 5, 4, // bottom
      3, 7, 6, 3, 6, 2, // top
      0, 4, 7, 0, 7, 3, // left
      1, 2, 6, 1, 6, 5, // right
    ];
    const triPos = new Float32Array(faceIdx.length * 3);
    for (let i = 0; i < faceIdx.length; i += 1) {
      const p = pts[faceIdx[i]];
      triPos[i * 3] = p[0];
      triPos[i * 3 + 1] = p[1];
      triPos[i * 3 + 2] = p[2];
    }
    const newWedgeGeo = new THREE.BufferGeometry();
    newWedgeGeo.setAttribute('position', new THREE.BufferAttribute(triPos, 3));
    newWedgeGeo.computeVertexNormals();
    if (camFrustumWedgeMesh.geometry) camFrustumWedgeMesh.geometry.dispose();
    camFrustumWedgeMesh.geometry = newWedgeGeo;

    // Crisp wireframe edges of the single selected frustum
    const edgePairs = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const edgePos = new Float32Array(edgePairs.length * 6);
    for (let i = 0; i < edgePairs.length; i += 1) {
      const [a, b] = edgePairs[i];
      const o = i * 6;
      edgePos[o] = pts[a][0]; edgePos[o + 1] = pts[a][1]; edgePos[o + 2] = pts[a][2];
      edgePos[o + 3] = pts[b][0]; edgePos[o + 4] = pts[b][1]; edgePos[o + 5] = pts[b][2];
    }
    const newEdgeGeo = new THREE.BufferGeometry();
    newEdgeGeo.setAttribute('position', new THREE.BufferAttribute(edgePos, 3));
    if (camFrustumEdgesObj.geometry) camFrustumEdgesObj.geometry.dispose();
    camFrustumEdgesObj.geometry = newEdgeGeo;

    // Subtle 2D ground footprint outline along Y = 0.02 in Hero space
    const footR = spec.channel === 'CAM_BACK' ? 2.65 : 2.90;
    const footW = footR * tanH;
    const footSegs = [
      [0.35, 0, -0.35 * tanH, footR, 0, -footW],
      [footR, 0, -footW, footR, 0, footW],
      [footR, 0, footW, 0.35, 0, 0.35 * tanH],
    ];
    const footPos = new Float32Array(footSegs.length * 6);
    for (let i = 0; i < footSegs.length; i += 1) {
      const s = footSegs[i];
      footPos.set(s, i * 6);
    }
    const newFootGeo = new THREE.BufferGeometry();
    newFootGeo.setAttribute('position', new THREE.BufferAttribute(footPos, 3));
    if (camFootprintObj.geometry) camFootprintObj.geometry.dispose();
    camFootprintObj.geometry = newFootGeo;

    builtFrustumChannel = spec.channel;
  }

  function applySelectedCameraHighlight(selectedChannel) {
    for (const [ch, entries] of cameraHighlightTargets.entries()) {
      const active = ch === selectedChannel;
      for (const entry of entries) {
        entry.mesh.material = active ? entry.highlightMat : entry.baseMat;
      }
    }
  }

  function isCameraFrustumVisibleAt(p) {
    if (!hasSensorFrustum) return false;
    if (isV4 && state.sensorLayerMode !== 'both' && state.sensorLayerMode !== 'camera') return false;
    const frustumIn = smoothstep(0.15, 0.21, p);
    const frustumOut = (isV4 || isV3) ? 1 - smoothstep(0.36, 0.46, p) : 1 - smoothstep(0.54, 0.62, p);
    return clamp(frustumIn * frustumOut, 0, 1) > 0.01;
  }

  function updateCameraFrustumVisual(p) {
    if (!camFrustumGroup || !THREE) return;
    const frustumIn = smoothstep(0.15, 0.21, p);
    const frustumOut = (isV4 || isV3) ? 1 - smoothstep(0.36, 0.46, p) : 1 - smoothstep(0.54, 0.62, p);
    const scrollIntensity = clamp(frustumIn * frustumOut, 0, 1);
    const layerAllowed = !isV4 || state.sensorLayerMode === 'both' || state.sensorLayerMode === 'camera';
    const intensity = isV4 && state.cameraViewPreset && layerAllowed && state.activeBeat >= 1
      ? Math.max(scrollIntensity, state.activeBeat === 1 ? 1 : 0)
      : scrollIntensity;

    camFrustumGroup.visible = hasSensorFrustum && layerAllowed && intensity > 0.01;
    if (!camFrustumGroup.visible) return;

    const spec = getNuScenesCameraSpec(state.selectedCameraChannel);
    if (builtFrustumChannel !== spec.channel) {
      rebuildFrustumGeometryForChannel(spec.channel);
    }

    if (isV4 && occlusionBvh) {
      camFrustumGroup.position.set(0, 0, 0);
      camFrustumGroup.rotation.set(0, 0, 0);
      if (camFootprintObj) camFootprintObj.position.set(0, 0, 0);
      if (camFootprintFillMesh) camFootprintFillMesh.visible = true;
    } else {
      if (camFootprintFillMesh) camFootprintFillMesh.visible = false;
      // Anchor at the exact selected cam_* node world position (moves cohesively with roof_lidar!)
      const camNode = cameraMountNodes.get(spec.channel);
      if (camNode) {
        camNode.updateWorldMatrix(true, false);
        camNode.getWorldPosition(_tmpVecA);
        camFrustumGroup.position.copy(_tmpVecA);
      } else {
        const explodeLift = 0.72 * state.explodeFactor;
        camFrustumGroup.position.set(lidarEmitterRest[0], lidarEmitterRest[1] - 0.04 + explodeLift, lidarEmitterRest[2]);
      }

      const theta = (spec.yawDeg * Math.PI) / 180;
      camFrustumGroup.rotation.set(0, theta, 0);

      // Keep ground footprint resting cleanly at y = 0.025 in world space
      if (camFootprintObj) {
        camFootprintObj.position.set(0, 0.025 - camFrustumGroup.position.y, 0);
      }
    }

    const cutawayDampen = isV4 ? 1 : 1 - 0.5 * smoothstep(0.38, 0.50, p);
    if (camFrustumWedgeMat) camFrustumWedgeMat.opacity = (isV4 ? 0.14 : isV3 ? 0.16 : 0.12) * cutawayDampen * intensity;
    if (camFrustumEdgesMat) camFrustumEdgesMat.opacity = (isV4 ? 0.88 : isV3 ? 0.88 : 0.78) * (isV4 ? 1 : 1 - 0.25 * smoothstep(0.38, 0.50, p)) * intensity;
    if (camFootprintFillMat) camFootprintFillMat.opacity = (isV4 ? 0.22 : 0) * intensity;
    if (camFootprintMat) camFootprintMat.opacity = (isV4 ? 0.76 : isV3 ? 0.58 : 0.42) * cutawayDampen * intensity;
  }

  function updateBevVisual(p) {
    if (!bevGroup) return;
    const bevIn = smoothstep(0.64, 0.72, p);
    const bevOut = 1 - smoothstep(0.90, 0.99, p);
    const scrollOpacity = clamp(bevIn * bevOut, 0, 1);
    const opacity = state.checkpointPreview ? Math.max(scrollOpacity, 0.45) : scrollOpacity;

    bevGroup.visible = opacity > 0.01;
    if (!bevGroup.visible) return;

    for (const item of bevMaterials) {
      item.mat.opacity = item.baseOpacity * opacity;
    }
    if (bevPointMat) {
      bevPointMat.opacity = (isV4 || isV3 ? 0.92 : isV2 ? 0.88 : 0.85) * opacity;
    }
    for (const item of labelAssets) {
      item.material.opacity = opacity;
    }

    for (const [frameIdx, obj] of bevCheckpointMeshes.entries()) {
      const isSelected = frameIdx === state.activeCheckpoint;
      obj.material.opacity = (isSelected ? 1.0 : 0.78) * opacity;
    }
  }

  function updateCamera(p) {
    if (!camera || !stageEl) return;
    const rect = stageEl.getBoundingClientRect();
    const w = Math.max(1, rect.width || win?.innerWidth || 1280);
    const h = Math.max(1, rect.height || win?.innerHeight || 720);
    const aspect = w / h;

    if (isV4 && state.cameraViewPreset) {
      camera.aspect = aspect;
      camera.fov = state.cameraViewPreset.fov || 38;
      camera.updateProjectionMatrix();
      camera.position.set(
        state.cameraViewPreset.pos[0],
        state.cameraViewPreset.pos[1],
        state.cameraViewPreset.pos[2]
      );
      camera.lookAt(
        state.cameraViewPreset.target[0],
        state.cameraViewPreset.target[1],
        state.cameraViewPreset.target[2]
      );
      camera.updateMatrixWorld(true);
      return;
    }

    if (isV4 && typeof carLookMod?.applyVf9V4CameraPose === 'function') {
      carLookMod.applyVf9V4CameraPose(camera, THREE, p, w, h, {
        config: carLookMod.VF9_V4_HERO_CAMERA_CONFIG,
      });
      return;
    }

    const keyframes = isV4
      ? v4Keyframes
      : isV3
        ? CAMERA_KEYFRAMES_V3
        : isV2
          ? CAMERA_KEYFRAMES_V2
          : CAMERA_KEYFRAMES_V1;
    const kf = sampleCameraKeyframe(p, keyframes);
    const isPortrait = aspect < 0.95;

    let effectiveFov = kf.fov;
    if (isPortrait) {
      effectiveFov = (isV4 || isModernStudio)
        ? Math.min(50, kf.fov + (1.0 - aspect) * 22)
        : Math.min(54, kf.fov + (1.0 - aspect) * 28);
    }

    camera.aspect = aspect;
    camera.fov = effectiveFov;
    camera.updateProjectionMatrix();

    _camPos.set(kf.pos[0], kf.pos[1], kf.pos[2]);
    _camTarget.set(kf.target[0], kf.target[1], kf.target[2]);

    if (isPortrait) {
      if (isV4 || isModernStudio) {
        // On portrait mobile (e.g. 390x844), keep entire vehicle cleanly inside viewport across all beats
        const beat0Weight = 1 - smoothstep(0.14, 0.28, p);
        const bevWeight = smoothstep(0.62, 0.76, p);
        const midWeight = clamp(1 - beat0Weight - bevWeight, 0, 1);
        const pullback = 1.42 * beat0Weight + 1.84 * midWeight + 1.26 * bevWeight;
        _camPos.sub(_camTarget).multiplyScalar(pullback).add(_camTarget);
        // Aim above vehicle in Beat 0 so car sits below top text/CTA; slightly lower in Beats 1-2 to clear bottom card
        _camTarget.y += 0.92 * beat0Weight - 0.38 * midWeight;
      } else {
        const pullback = 1.48;
        _camPos.sub(_camTarget).multiplyScalar(pullback).add(_camTarget);
        _camTarget.y -= 0.42 * (1 - smoothstep(0.62, 0.76, p));
      }
    } else if (w > 768) {
      // Shift camera target toward screen-left on wide viewports so car stays center-right with zero overlap
      const narrowDesktopBoost = aspect < 1.56 ? ((isV4 || isModernStudio) ? 1.18 : 1.28) : 1.0;
      if (aspect < 1.56) {
        _camPos.sub(_camTarget).multiplyScalar((isV4 || isModernStudio) ? 1.26 : 1.12).add(_camTarget);
      }
      const desktopFactor = clamp((w - 768) / 256, 0.78, 1.0);
      _camForward.subVectors(_camTarget, _camPos).normalize();
      _camRight.crossVectors(_camForward, _yAxis).normalize();
      _camTarget.addScaledVector(_camRight, -kf.shift * desktopFactor * narrowDesktopBoost);
    }

    camera.position.copy(_camPos);
    camera.lookAt(_camTarget);
    camera.updateMatrixWorld(true);
  }

  function applyProgressInternal(rawP, { render = true } = {}) {
    const raw = clamp(rawP, 0, 1);
    const beat = progressToBeat(raw);
    const effective = state.reducedMotion ? BEAT_TARGET_PROGRESS[beat] : raw;

    const prevBeat = state.activeBeat;
    const prevProgress = state.progress;
    const prevWetness = state.wetness;
    state.rawProgress = raw;
    state.progress = effective;
    state.activeBeat = beat;
    state.explodeFactor = isV4 ? 0 : computeExplodeFactor(effective);

    if (THREE && state.glbLoaded) {
      if (isV4 && urbanStreet) {
        state.wetness = urbanStreet.updateWeather(effective, {
          reducedMotion: state.reducedMotion,
          weatherOverride: state.weatherOverride,
        });
        if (carLookResult && typeof carLookResult.setWetness === 'function') {
          carLookResult.setWetness(state.wetness);
        }
        if (!state.reducedMotion && state.wetness > 0.15 && Math.abs(state.wetness - prevWetness) > 0.002) {
          rainBurstUntilTs = performance.now() + 220;
        }
        if (!state.reducedMotion && beat === 1 && state.lidarAzimuthOverrideRad === null && Math.abs(effective - prevProgress) > 0.002) {
          sweepBurstUntilTs = performance.now() + 220;
        }
      } else if (isV3 && floorDeckMat) {
        const cutawayFall = smoothstep(0.36, 0.48, effective) * (1 - smoothstep(0.58, 0.70, effective));
        floorDeckMat.opacity = lerp(0.96, 0.42, cutawayFall);
      }
      updatePartTransforms(state.explodeFactor);
      updateCamera(effective);
      updateLidarSweepVisual(effective);
      updateCameraFrustumVisual(effective);
      updateBevVisual(effective);
    }

    syncDomState();

    if (render) {
      if (state.reducedMotion) {
        if (prevBeat !== beat || state.renderCount === 0) {
          renderFrameNow();
        }
      } else {
        renderFrameNow();
      }
    }

    startLoopIfNeeded();
  }

  function computeScrollProgress() {
    if (!trackEl || !win) return 0;
    const rect = trackEl.getBoundingClientRect();
    const topOffset = 56;
    const stageH = stickyEl ? stickyEl.getBoundingClientRect().height : Math.max(1, win.innerHeight - topOffset);
    const scrollable = Math.max(1, rect.height - stageH);
    return clamp(-(rect.top - topOffset) / scrollable, 0, 1);
  }

  function buildCutawayLabelsGroup() {
    if (!isV3) return;
    const specs = [
      { key: 'roof_lidar', text: 'Cụm LiDAR + 6 Cam' },
      { key: 'front_doors', text: 'Cửa trước' },
      { key: 'rear_doors', text: 'Cửa sau' },
      { key: 'underbody', text: 'Khung gầm' },
      { key: 'wheel_FR', text: 'Bánh xe 21"' },
    ];
    for (const item of specs) {
      const lbl = createLabelSprite(THREE, item.text, '#2DD4BF', '#F8FAFC', false, 1.24);
      lbl.sprite.visible = false;
      scene.add(lbl.sprite);
      cutawayLabelAssets.push({ key: item.key, ...lbl });
      disposables.push(lbl.texture, lbl.material);
    }
  }

  function buildStudioEnvironmentAndOverlays() {
    if (isV4) {
      scene.background = null;
      renderer.setClearColor(0x000000, 0);
      pmremGenerator = new THREE.PMREMGenerator(renderer);
      if (typeof carLookMod?.buildVf9V4UrbanPmrem === 'function') {
        v4DryEnvRT = carLookMod.buildVf9V4UrbanPmrem(renderer, THREE, { wetness: 0 });
        v4WetEnvRT = carLookMod.buildVf9V4UrbanPmrem(renderer, THREE, { wetness: 1 });
      }
      urbanStreet = createUrbanStreetV4(THREE, {
        scene,
        renderer,
        pmremGenerator,
        externalDryEnvRT: v4DryEnvRT,
        externalWetEnvRT: v4WetEnvRT,
        basePath: '/home/assets/street/',
      });
      urbanStreet.texturesReadyPromise.then(() => {
        if (!state.disposed && state.glbLoaded) {
          scheduleSingleFrame();
        }
      });
    } else if (isModernStudio) {
      scene.background = null; // Transparent WebGL canvas over twilight (v3) or porcelain (v2) multi-plane CSS backdrop
      renderer.setClearColor(0x000000, 0);
    } else {
      scene.background = new THREE.Color(0x090d16);
      renderer.setClearColor(0x090d16, 1);
    }

    if (!isV4) {
      pmremGenerator = new THREE.PMREMGenerator(renderer);
      if (isV3) {
        const studioEnv = createTwilightStudioEnvScene(THREE);
        envRT = pmremGenerator.fromScene(studioEnv.envScene, 0.03);
        studioEnv.dispose();
        scene.environment = envRT.texture;
        scene.environmentIntensity = 1.15;
      } else {
        const RoomEnv = options._RoomEnvironmentClass;
        if (RoomEnv) {
          envRT = pmremGenerator.fromScene(new RoomEnv(), 0.04);
          scene.environment = envRT.texture;
          scene.environmentIntensity = isV2 ? 1.08 : 0.85;
        }
      }
    }

    if (isV4) {
      // Lighting & sky dome provided by createUrbanStreetV4()
    } else if (isV3) {
      // Intentional automotive twilight studio: long neutral overhead softboxes + camera-side grazing fill + restrained rear horizon rim
      const overheadKey = new THREE.DirectionalLight(0xfafcff, 2.25);
      overheadKey.position.set(2.8, 7.6, -2.6);
      overheadKey.castShadow = true;
      overheadKey.shadow.mapSize.set(1024, 1024);
      overheadKey.shadow.camera.near = 1.0;
      overheadKey.shadow.camera.far = 16.0;
      overheadKey.shadow.camera.left = -4.2;
      overheadKey.shadow.camera.right = 4.2;
      overheadKey.shadow.camera.top = 4.2;
      overheadKey.shadow.camera.bottom = -4.2;
      overheadKey.shadow.bias = -0.0004;
      overheadKey.shadow.normalBias = 0.015;
      scene.add(overheadKey);

      const overheadStrip = new THREE.DirectionalLight(0xf4f8fb, 1.12);
      overheadStrip.position.set(-0.6, 6.8, 0.2);
      scene.add(overheadStrip);

      // Neutral camera-side (-Z / front-left 3/4) grazing fill illuminating doors, closed EV nose, & 21" spokes
      const cameraSideFill = new THREE.DirectionalLight(0xf0f6fc, 1.42);
      cameraSideFill.position.set(5.4, 1.45, -6.4);
      scene.add(cameraSideFill);

      const flankGrazingFill = new THREE.DirectionalLight(0xe4eff9, 1.05);
      flankGrazingFill.position.set(-0.6, 1.65, -7.8);
      scene.add(flankGrazingFill);

      const horizonRim = new THREE.DirectionalLight(0xefa6ba, 0.56);
      horizonRim.position.set(-6.8, 2.0, 5.2);
      scene.add(horizonRim);

      const hemi = new THREE.HemisphereLight(0x8899c8, 0x141821, 0.52);
      scene.add(hemi);
    } else if (isV2) {
      // Bright automotive softbox studio lighting defining crisp white clearcoat reflections
      const overheadKey = new THREE.DirectionalLight(0xfffdf9, 2.05);
      overheadKey.position.set(2.8, 7.6, -2.6);
      overheadKey.castShadow = true;
      overheadKey.shadow.mapSize.set(1024, 1024);
      overheadKey.shadow.camera.near = 1.0;
      overheadKey.shadow.camera.far = 16.0;
      overheadKey.shadow.camera.left = -4.2;
      overheadKey.shadow.camera.right = 4.2;
      overheadKey.shadow.camera.top = 4.2;
      overheadKey.shadow.camera.bottom = -4.2;
      overheadKey.shadow.bias = -0.0004;
      overheadKey.shadow.normalBias = 0.015;
      scene.add(overheadKey);

      const overheadStrip = new THREE.DirectionalLight(0xffffff, 1.15);
      overheadStrip.position.set(-0.8, 6.8, 0.5);
      scene.add(overheadStrip);

      const frontFill = new THREE.DirectionalLight(0xf3f7ff, 0.88);
      frontFill.position.set(5.6, 2.2, -5.2);
      scene.add(frontFill);

      const rearRim = new THREE.DirectionalLight(0xfff6ee, 0.96);
      rearRim.position.set(-5.6, 2.6, 4.8);
      scene.add(rearRim);

      const hemi = new THREE.HemisphereLight(0xfcf8f5, 0xe8dfd7, 0.65);
      scene.add(hemi);
    } else {
      const overheadKey = new THREE.DirectionalLight(0xffffff, 1.85);
      overheadKey.position.set(2.4, 7.2, -2.8);
      overheadKey.castShadow = true;
      overheadKey.shadow.mapSize.set(1024, 1024);
      overheadKey.shadow.camera.near = 1.0;
      overheadKey.shadow.camera.far = 16.0;
      overheadKey.shadow.camera.left = -4.2;
      overheadKey.shadow.camera.right = 4.2;
      overheadKey.shadow.camera.top = 4.2;
      overheadKey.shadow.camera.bottom = -4.2;
      overheadKey.shadow.bias = -0.0005;
      scene.add(overheadKey);

      const overheadStrip = new THREE.DirectionalLight(0xf8fafc, 0.85);
      overheadStrip.position.set(-0.6, 6.4, 0.4);
      scene.add(overheadStrip);

      const frontFill = new THREE.DirectionalLight(0xbfdbfe, 0.65);
      frontFill.position.set(5.5, 2.1, -5.5);
      scene.add(frontFill);

      const rearRim = new THREE.DirectionalLight(0xe2e8f0, 0.78);
      rearRim.position.set(-5.6, 2.5, 4.6);
      scene.add(rearRim);

      const ambient = new THREE.AmbientLight(0xcbd5e1, 0.2);
      scene.add(ambient);
    }

    if (isV4) {
      // Road & sidewalks already rendered by createUrbanStreetV4()
    } else if (isV3) {
      // True dark matte graphite test-ground deck (#151922-#1D222E) with zero grazing Fresnel glare + seamless horizon fade
      const deckTex = createTwilightDeckTexture(THREE);
      const deckAlpha = createTwilightDeckAlphaTexture(THREE);
      const deckGeo = new THREE.PlaneGeometry(64, 64);
      floorDeckMat = new THREE.MeshBasicMaterial({
        map: deckTex,
        alphaMap: deckAlpha,
        transparent: true,
        opacity: 0.98,
        depthWrite: false,
      });
      const deckMesh = new THREE.Mesh(deckGeo, floorDeckMat);
      deckMesh.rotation.x = -Math.PI / 2;
      deckMesh.position.y = -0.002;
      deckMesh.renderOrder = -2;
      scene.add(deckMesh);
      disposables.push(deckTex, deckAlpha, deckGeo, floorDeckMat);
    } else {
      // Pearl cyclorama floor (v2) or dark spotlight pool (v1) + ShadowMaterial contact shadow catcher
      const floorTex = createFloorSpotlightTexture(THREE, isV2);
      const floorAlpha = createFloorAlphaTexture(THREE);
      const floorGeo = new THREE.CircleGeometry(24, 64);
      const floorMat = new THREE.MeshBasicMaterial({
        map: floorTex,
        alphaMap: floorAlpha,
        transparent: true,
        opacity: isV2 ? 0.72 : 1.0,
        depthWrite: false,
      });
      const floorMesh = new THREE.Mesh(floorGeo, floorMat);
      floorMesh.rotation.x = -Math.PI / 2;
      floorMesh.position.y = -0.002;
      floorMesh.renderOrder = -2;
      scene.add(floorMesh);
      disposables.push(floorTex, floorAlpha, floorGeo, floorMat);
    }

    const shadowCatchGeo = new THREE.CircleGeometry(15, 48);
    const shadowCatchMat = new THREE.ShadowMaterial({
      color: isV4 ? 0x05070b : isV3 ? 0x04060c : isV2 ? 0x202531 : 0x020409,
      opacity: isV4 ? 0.34 : isV3 ? 0.56 : isV2 ? 0.26 : 0.6,
    });
    const shadowCatchMesh = new THREE.Mesh(shadowCatchGeo, shadowCatchMat);
    shadowCatchMesh.rotation.x = -Math.PI / 2;
    shadowCatchMesh.position.y = 0.001;
    shadowCatchMesh.receiveShadow = true;
    shadowCatchMesh.renderOrder = -1;
    scene.add(shadowCatchMesh);
    disposables.push(shadowCatchGeo, shadowCatchMat);

    const shadowTex = createSoftShadowTexture(THREE, isV4 ? 0.56 : isV3 ? 0.72 : isV2 ? 0.34 : 0.8, isV2);
    const mainShadowGeo = new THREE.PlaneGeometry(6.4, 3.2);
    const mainShadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      opacity: isV4 ? 0.54 : isV3 ? 0.70 : isV2 ? 0.34 : 0.85,
      depthWrite: false,
    });
    mainShadowMesh = new THREE.Mesh(mainShadowGeo, mainShadowMat);
    mainShadowMesh.rotation.x = -Math.PI / 2;
    mainShadowMesh.position.y = 0.003;
    scene.add(mainShadowMesh);
    disposables.push(shadowTex, mainShadowGeo, mainShadowMat);

    // Per-wheel dynamic contact shadows during cutaway explosion
    const wheelShadowGeo = new THREE.PlaneGeometry(1.15, 0.85);
    for (const key of ['wheel_FL', 'wheel_FR', 'wheel_RL', 'wheel_RR']) {
      const mat = new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const m = new THREE.Mesh(wheelShadowGeo, mat);
      m.rotation.x = -Math.PI / 2;
      m.visible = false;
      scene.add(m);
      partShadows.set(key, m);
      disposables.push(mat);
    }
    disposables.push(wheelShadowGeo);

    // Technical joint alignment leader lines (10 segments)
    const leaderGeo = new THREE.BufferGeometry();
    const leaderBuf = new Float32Array(10 * 6);
    leaderLineAttr = new THREE.BufferAttribute(leaderBuf, 3);
    leaderGeo.setAttribute('position', leaderLineAttr);
    const leaderMat = new THREE.LineBasicMaterial({
      color: isV3 ? 0x5eead4 : isV2 ? 0x0f766e : 0x7dd3fc,
      transparent: true,
      opacity: 0,
    });
    leaderLinesObj = new THREE.LineSegments(leaderGeo, leaderMat);
    leaderLinesObj.visible = false;
    leaderLinesObj.frustumCulled = false;
    scene.add(leaderLinesObj);
    disposables.push(leaderGeo, leaderMat);

    // Beat 1: Roof LiDAR teal range sweep + grounded 3D range returns
    buildLidarSweepGroup();

    // Beat 1 & Cutaway: Single selected fixed nuScenes camera optical frustum
    buildCameraFrustumOverlay();

    // Beat 2: Contextual cutaway assembly labels (v3)
    buildCutawayLabelsGroup();

    // Beat 3: BEV / 3D Annotation layer distinguishing ego vehicle vs target car
    buildBevAnnotationGroup();
  }

  function buildLidarSweepGroup() {
    lidarSweepGroup = new THREE.Group();
    lidarSweepGroup.name = 'vf9_lidar_sweep_overlay';
    lidarSweepGroup.visible = false;
    scene.add(lidarSweepGroup);

    sweepRotor = new THREE.Group();
    sweepRotor.position.set(lidarEmitterRest[0], lidarEmitterRest[1], lidarEmitterRest[2]);
    lidarSweepGroup.add(sweepRotor);

    const fanSegments = 18;
    const fanInner = 0.20;
    const fanRadius = 11.2;
    const fanSpread = 0.22;
    const triPos = [];
    const triCol = [];
    for (let i = 0; i < fanSegments; i += 1) {
      const a0 = -fanSpread * 0.5 + (i / fanSegments) * fanSpread;
      const a1 = -fanSpread * 0.5 + ((i + 1) / fanSegments) * fanSpread;
      const ix0 = Math.cos(a0) * fanInner;
      const iz0 = Math.sin(a0) * fanInner;
      const ix1 = Math.cos(a1) * fanInner;
      const iz1 = Math.sin(a1) * fanInner;
      const x0 = Math.cos(a0) * fanRadius;
      const z0 = Math.sin(a0) * fanRadius;
      const x1 = Math.cos(a1) * fanRadius;
      const z1 = Math.sin(a1) * fanRadius;
      const e0 = Math.max(0.15, 1 - Math.abs(i / fanSegments - 0.5) * 1.8);
      const e1 = Math.max(0.15, 1 - Math.abs((i + 1) / fanSegments - 0.5) * 1.8);
      triPos.push(ix0, -0.02, iz0, x0, -0.95, z0, x1, -0.95, z1);
      triPos.push(ix0, -0.02, iz0, x1, -0.95, z1, ix1, -0.02, iz1);
      if (isV3) {
        // Luminous teal range sweep (#14B8A6 -> #5EEAD4) over matte dark graphite
        triCol.push(0.18, 0.85, 0.78, 0.06 * e0, 0.56 * e0, 0.50 * e0, 0.06 * e1, 0.56 * e1, 0.50 * e1);
        triCol.push(0.18, 0.85, 0.78, 0.06 * e1, 0.56 * e1, 0.50 * e1, 0.18, 0.85, 0.78);
      } else if (isV2) {
        // Teal range sweep (#0F766E -> #0D9488) readable on bright porcelain/pearl
        triCol.push(0.05, 0.58, 0.53, 0.06 * e0, 0.46 * e0, 0.43 * e0, 0.06 * e1, 0.46 * e1, 0.43 * e1);
        triCol.push(0.05, 0.58, 0.53, 0.06 * e1, 0.46 * e1, 0.43 * e1, 0.05, 0.58, 0.53);
      } else {
        triCol.push(0.22, 0.82, 0.99, 0.04 * e0, 0.24 * e0, 0.34 * e0, 0.04 * e1, 0.24 * e1, 0.34 * e1);
        triCol.push(0.22, 0.82, 0.99, 0.04 * e1, 0.24 * e1, 0.34 * e1, 0.22, 0.82, 0.99);
      }
    }
    const fanGeo = new THREE.BufferGeometry();
    fanGeo.setAttribute('position', new THREE.Float32BufferAttribute(triPos, 3));
    fanGeo.setAttribute('color', new THREE.Float32BufferAttribute(triCol, 3));
    sweepFanMat = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      blending: isV4 || isV2 ? THREE.NormalBlending : THREE.AdditiveBlending,
      depthTest: true,
      depthWrite: false,
    });
    const fanMesh = new THREE.Mesh(fanGeo, sweepFanMat);
    sweepRotor.add(fanMesh);
    disposables.push(fanGeo, sweepFanMat);

    const beamGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(fanInner, -0.02, 0),
      new THREE.Vector3(fanRadius, -0.95, 0),
    ]);
    sweepBeamMat = new THREE.LineBasicMaterial({
      color: isV4 || isV3 ? 0x5eead4 : isV2 ? 0x0f766e : 0x7dd3fc,
      transparent: true,
      opacity: 0,
      depthTest: true,
      depthWrite: false,
    });
    const beamLine = new THREE.Line(beamGeo, sweepBeamMat);
    sweepRotor.add(beamLine);
    disposables.push(beamGeo, sweepBeamMat);

    if (isV4) {
      const v4FanSegs = 24;
      const v4FanGeo = new THREE.BufferGeometry();
      const v4FanPos = new Float32Array(v4FanSegs * 18);
      const v4FanCols = new Float32Array(v4FanSegs * 18);
      for (let i = 0; i < v4FanSegs; i += 1) {
        const e0 = Math.max(0.18, 1 - Math.abs(i / v4FanSegs - 0.5) * 1.8);
        const e1 = Math.max(0.18, 1 - Math.abs((i + 1) / v4FanSegs - 0.5) * 1.8);
        const o = i * 18;
        // Inner edge bright cyan-teal, outer edge crisp translucent teal
        v4FanCols[o] = 0.22; v4FanCols[o + 1] = 0.90; v4FanCols[o + 2] = 0.82;
        v4FanCols[o + 3] = 0.08 * e0; v4FanCols[o + 4] = 0.72 * e0; v4FanCols[o + 5] = 0.65 * e0;
        v4FanCols[o + 6] = 0.08 * e1; v4FanCols[o + 7] = 0.72 * e1; v4FanCols[o + 8] = 0.65 * e1;
        v4FanCols[o + 9] = 0.22; v4FanCols[o + 10] = 0.90; v4FanCols[o + 11] = 0.82;
        v4FanCols[o + 12] = 0.08 * e1; v4FanCols[o + 13] = 0.72 * e1; v4FanCols[o + 14] = 0.65 * e1;
        v4FanCols[o + 15] = 0.22; v4FanCols[o + 16] = 0.90; v4FanCols[o + 17] = 0.82;
      }
      v4FanPosAttr = new THREE.BufferAttribute(v4FanPos, 3);
      v4FanGeo.setAttribute('position', v4FanPosAttr);
      v4FanGeo.setAttribute('color', new THREE.BufferAttribute(v4FanCols, 3));
      v4FanMesh = new THREE.Mesh(v4FanGeo, sweepFanMat);
      v4FanMesh.frustumCulled = false;
      v4FanMesh.renderOrder = 6;
      v4FanMesh.visible = false;
      lidarSweepGroup.add(v4FanMesh);

      const v4BeamGeo = new THREE.BufferGeometry();
      const v4BeamBuf = new Float32Array(6);
      v4BeamPosAttr = new THREE.BufferAttribute(v4BeamBuf, 3);
      v4BeamGeo.setAttribute('position', v4BeamPosAttr);
      v4BeamLine = new THREE.Line(v4BeamGeo, sweepBeamMat);
      v4BeamLine.frustumCulled = false;
      v4BeamLine.renderOrder = 7;
      v4BeamLine.visible = false;
      lidarSweepGroup.add(v4BeamLine);
      disposables.push(v4FanGeo, v4BeamGeo);
    }

    // Optical ring strictly around the central LiDAR housing
    const ringGeo = new THREE.RingGeometry(0.095, 0.135, 36);
    emitterRingMat = new THREE.MeshBasicMaterial({
      color: isV3 ? 0x2dd4bf : isV2 ? 0x0d9488 : 0x38bdf8,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
    });
    emitterRingMesh = new THREE.Mesh(ringGeo, emitterRingMat);
    emitterRingMesh.rotation.x = -Math.PI / 2;
    emitterRingMesh.position.set(lidarEmitterRest[0], lidarEmitterRest[1] + 0.02, lidarEmitterRest[2]);
    lidarSweepGroup.add(emitterRingMesh);
    disposables.push(ringGeo, emitterRingMat);

    // Grounded 3D LiDAR point cloud returns (concentric road rings + nearby vehicle flank)
    const pts = [];
    const cols = [];
    const angles = [];

    for (let rIdx = 0; rIdx < 10; rIdx += 1) {
      const radius = 3.2 + rIdx * 0.95;
      const steps = 48 + rIdx * 8;
      for (let i = 0; i < steps; i += 1) {
        const ang = (i / steps) * Math.PI * 2 + rIdx * 0.13;
        const px = lidarEmitterRest[0] + Math.cos(ang) * radius;
        const pz = Math.sin(ang) * radius;
        const py = 0.025 + Math.sin(i * 2.1 + rIdx) * 0.008;
        pts.push(px, py, pz);
        if (isV3) cols.push(0.11, 0.68, 0.62);
        else if (isV2) cols.push(0.06, 0.42, 0.39);
        else cols.push(0.22, 0.74, 0.97);
        angles.push(ang);
      }
    }

    for (let s = 0; s < 64; s += 1) {
      const u = s / 63;
      const px = 4.5 + u * 4.3;
      const pz = 3.15 + Math.sin(u * 2.4) * 0.18;
      const py = 0.25 + (s % 4) * 0.26;
      pts.push(px, py, pz);
      if (isV3) cols.push(0.18, 0.80, 0.74);
      else if (isV2) cols.push(0.04, 0.36, 0.33);
      else cols.push(0.42, 0.88, 1.0);
      angles.push(Math.atan2(pz, px - lidarEmitterRest[0]));
    }

    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    ptGeo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
    scanPointBaseColors = new Float32Array(cols);
    scanPointAngles = new Float32Array(angles);
    scanPointsMat = new THREE.PointsMaterial({
      size: isV4 || isModernStudio ? 3.8 : 3.4,
      sizeAttenuation: false,
      vertexColors: true,
      transparent: true,
      opacity: 0,
      depthTest: true,
      depthWrite: false,
    });
    scanPointsObj = new THREE.Points(ptGeo, scanPointsMat);
    scanPointsObj.frustumCulled = false;
    scanPointsObj.renderOrder = 6;
    lidarSweepGroup.add(scanPointsObj);
    disposables.push(ptGeo, scanPointsMat);
  }

  function buildCameraFrustumOverlay() {
    camFrustumGroup = new THREE.Group();
    camFrustumGroup.name = 'vf9_selected_camera_frustum';
    camFrustumGroup.visible = false;
    scene.add(camFrustumGroup);

    const placeholderGeo1 = new THREE.BufferGeometry();
    const placeholderGeo2 = new THREE.BufferGeometry();
    const placeholderGeo3 = new THREE.BufferGeometry();
    const placeholderGeo4 = new THREE.BufferGeometry();

    camFrustumWedgeMat = new THREE.MeshBasicMaterial({
      color: isV4 ? 0x0ea5e9 : isV3 ? 0x14b8a6 : 0x0d9488,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthTest: true,
      depthWrite: false,
    });
    camFrustumWedgeMesh = new THREE.Mesh(placeholderGeo1, camFrustumWedgeMat);
    camFrustumWedgeMesh.renderOrder = isV4 ? 6 : 8;
    camFrustumWedgeMesh.frustumCulled = false;
    camFrustumGroup.add(camFrustumWedgeMesh);

    camFrustumEdgesMat = new THREE.LineBasicMaterial({
      color: isV4 ? 0x38bdf8 : isV3 ? 0x5eead4 : 0x0f766e,
      transparent: true,
      opacity: 0,
      depthTest: true,
      depthWrite: false,
    });
    camFrustumEdgesObj = new THREE.LineSegments(placeholderGeo2, camFrustumEdgesMat);
    camFrustumEdgesObj.renderOrder = isV4 ? 7 : 9;
    camFrustumEdgesObj.frustumCulled = false;
    camFrustumGroup.add(camFrustumEdgesObj);

    camFootprintFillMat = new THREE.MeshBasicMaterial({
      color: 0x0d9488,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthTest: true,
      depthWrite: false,
    });
    camFootprintFillMesh = new THREE.Mesh(placeholderGeo4, camFootprintFillMat);
    camFootprintFillMesh.renderOrder = 5;
    camFootprintFillMesh.frustumCulled = false;
    camFootprintFillMesh.visible = false;
    camFrustumGroup.add(camFootprintFillMesh);

    camFootprintMat = new THREE.LineBasicMaterial({
      color: isV4 ? 0x2dd4bf : isV3 ? 0x2dd4bf : 0x0d9488,
      transparent: true,
      opacity: 0,
      depthTest: true,
      depthWrite: false,
    });
    camFootprintObj = new THREE.LineSegments(placeholderGeo3, camFootprintMat);
    camFootprintObj.renderOrder = isV4 ? 6 : 7;
    camFootprintObj.frustumCulled = false;
    camFrustumGroup.add(camFootprintObj);

    rebuildFrustumGeometryForChannel(state.selectedCameraChannel);
    disposables.push(camFrustumWedgeMat, camFrustumEdgesMat, camFootprintFillMat, camFootprintMat);
  }

  function buildBevAnnotationGroup() {
    bevGroup = new THREE.Group();
    bevGroup.name = 'vf9_bev_annotation_layer';
    bevGroup.visible = false;
    scene.add(bevGroup);

    const addLineObj = (geo, colorHex, baseOpacity) => {
      const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0 });
      const obj = new THREE.LineSegments(geo, mat);
      obj.renderOrder = 10;
      bevGroup.add(obj);
      bevMaterials.push({ mat, baseOpacity });
      disposables.push(geo, mat);
      return obj;
    };

    if (isV4 || isV3) {
      // Crisp BEV metric coordinate grid (4 m spacing over X in [-16, 16], Z in [-12, 12])
      const gridVerts = [];
      for (let gx = -16; gx <= 16; gx += 4) {
        gridVerts.push(gx, 0.015, -12, gx, 0.015, 12);
      }
      for (let gz = -12; gz <= 12; gz += 4) {
        gridVerts.push(-16, 0.015, gz, 16, 0.015, gz);
      }
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridVerts, 3));
      addLineObj(gridGeo, isV4 ? 0x94a3b8 : 0x475569, isV4 ? 0.36 : 0.32);
    }

    const ringColor = isV4 || isV3 ? 0x14b8a6 : isV2 ? 0x0f766e : 0x38bdf8;
    for (const r of [4, 8, 12, 16]) {
      const segs = 72;
      const ringVerts = new Float32Array(segs * 6);
      for (let i = 0; i < segs; i += 1) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        const o = i * 6;
        ringVerts[o] = Math.cos(a0) * r;
        ringVerts[o + 1] = 0.02;
        ringVerts[o + 2] = Math.sin(a0) * r;
        ringVerts[o + 3] = Math.cos(a1) * r;
        ringVerts[o + 4] = 0.02;
        ringVerts[o + 5] = Math.sin(a1) * r;
      }
      const rg = new THREE.BufferGeometry();
      rg.setAttribute('position', new THREE.BufferAttribute(ringVerts, 3));
      addLineObj(rg, ringColor, r === 8 ? (isV4 || isModernStudio ? 0.44 : 0.34) : (isV4 || isModernStudio ? 0.26 : 0.18));
    }

    // Distinct Ego Data-Collection Vehicle frame (VF 9 with sensor rig)
    const egoGeo = createWireframeBoxGeometry(THREE, 2.04, 1.72, 5.14);
    const egoBox = addLineObj(egoGeo, isV4 || isV3 ? 0xe2e8f0 : isV2 ? 0x202531 : 0x94a3b8, isV4 || isV3 ? 0.78 : isV2 ? 0.56 : 0.45);
    egoBox.position.set(0, 0.86, 0);

    if (isV4 || isModernStudio) {
      const egoLbl = (isV4 || isV3)
        ? createLabelSprite(THREE, 'Xe thu thập (VF 9)', '#94A3B8', '#F8FAFC', false)
        : createLabelSprite(THREE, 'Xe thu thập (VF 9)', '#202531', '#202531', true);
      egoLbl.sprite.position.set(0, 2.35, -0.35);
      bevGroup.add(egoLbl.sprite);
      labelAssets.push(egoLbl);
      disposables.push(egoLbl.texture, egoLbl.material);
    }

    // Distinct Target Car Being Labeled (car-01 trajectory across F0..F6 in adjacent lane +Z)
    const frames = [
      { id: 0, x: -6.0, z: 3.7, yaw: -0.06, kind: 'anchor', label: (isV4 || isModernStudio) ? 'F0 · Mốc chuẩn' : 'F0 · Anchor' },
      { id: 1, x: -3.85, z: 3.82, yaw: -0.04, kind: 'draft', label: null },
      { id: 2, x: -1.7, z: 3.92, yaw: 0.0, kind: 'draft', label: 'F1–F3 · Nội suy' },
      { id: 3, x: 0.45, z: 3.95, yaw: 0.04, kind: 'draft', label: null },
      { id: 4, x: 2.6, z: 3.85, yaw: 0.08, kind: 'anchor', label: (isV4 || isModernStudio) ? 'F4 · Mốc cắt' : 'F4 · Anchor' },
      { id: 5, x: 4.75, z: 3.65, yaw: 0.11, kind: 'forward', label: null },
      { id: 6, x: 6.9, z: 3.35, yaw: 0.14, kind: 'forward', label: 'F5–F6 · Dự báo' },
    ];

    const unitBoxGeo = createWireframeBoxGeometry(THREE, 1.88, 1.52, 4.52);
    disposables.push(unitBoxGeo);

    const trajPts = [];
    for (const f of frames) {
      trajPts.push(new THREE.Vector3(f.x, 0.12, f.z));
      const color = (isV4 || isV3)
        ? (f.kind === 'anchor' ? 0x2dd4bf : f.kind === 'draft' ? 0xf59e0b : 0xfb923c)
        : isV2
          ? (f.kind === 'anchor' ? 0x0f766e : f.kind === 'draft' ? 0xb45309 : 0xd97706)
          : (f.kind === 'anchor' ? 0x38bdf8 : f.kind === 'draft' ? 0xf59e0b : 0xfb923c);
      const baseOpacity = f.kind === 'anchor' ? 0.96 : f.kind === 'draft' ? 0.86 : 0.80;
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0 });
      const mesh = new THREE.LineSegments(unitBoxGeo, mat);
      mesh.position.set(f.x, 0.76, f.z);
      mesh.rotation.y = f.yaw;
      mesh.renderOrder = 10;
      bevGroup.add(mesh);
      bevMaterials.push({ mat, baseOpacity });
      disposables.push(mat);

      if (f.id === 0 || f.id === 2 || f.id === 4) {
        bevCheckpointMeshes.set(f.id, mesh);
      }

      if (f.label) {
        const borderCol = (isV4 || isV3)
          ? (f.kind === 'anchor' ? '#2DD4BF' : f.kind === 'draft' ? '#F59E0B' : '#FB923C')
          : isV2
            ? (f.kind === 'anchor' ? '#0F766E' : '#B45309')
            : (f.kind === 'anchor' ? '#38bdf8' : f.kind === 'draft' ? '#f59e0b' : '#fb923c');
        const textCol = (isV4 || isV3)
          ? (f.kind === 'anchor' ? '#CCFBF1' : f.kind === 'draft' ? '#FEF3C7' : '#FFEDD5')
          : isV2
            ? (f.kind === 'anchor' ? '#115E59' : '#92400E')
            : (f.kind === 'anchor' ? '#e0f2fe' : '#fef3c7');
        const lbl = createLabelSprite(THREE, f.label, borderCol, textCol, isV2);
        lbl.sprite.position.set(f.x, 2.15, f.z);
        bevGroup.add(lbl.sprite);
        labelAssets.push(lbl);
        disposables.push(lbl.texture, lbl.material);
      }
    }

    const trajGeo = new THREE.BufferGeometry().setFromPoints(trajPts);
    const trajMat = new THREE.LineBasicMaterial({
      color: (isV4 || isV3) ? 0x2dd4bf : isV2 ? 0x0f766e : 0x7dd3fc,
      transparent: true,
      opacity: 0,
    });
    const trajLine = new THREE.Line(trajGeo, trajMat);
    trajLine.renderOrder = 10;
    bevGroup.add(trajLine);
    bevMaterials.push({ mat: trajMat, baseOpacity: 0.80 });
    disposables.push(trajGeo, trajMat);

    // Sparse BEV LiDAR returns along road corridor & target vehicle frames
    const bPts = [];
    const bCols = [];
    for (let i = 0; i < 240; i += 1) {
      const ang = (i / 240) * Math.PI * 2;
      const r = 5.0 + (i % 6) * 2.1;
      bPts.push(Math.cos(ang) * r, 0.04, Math.sin(ang) * r);
      if (isV4 || isV3) bCols.push(0.14, 0.72, 0.66);
      else if (isV2) bCols.push(0.06, 0.46, 0.43);
      else bCols.push(0.22, 0.65, 0.9);
    }
    for (const f of frames) {
      const isAnchor = f.kind === 'anchor';
      for (let s = 0; s < 18; s += 1) {
        const lx = -2.0 + (s / 17) * 4.0;
        const lz = s % 2 === 0 ? -0.9 : 0.9;
        const cosY = Math.cos(f.yaw);
        const sinY = Math.sin(f.yaw);
        bPts.push(f.x + lx * cosY + lz * sinY, 0.35 + (s % 3) * 0.25, f.z - lx * sinY + lz * cosY);
        if (isV4 || isV3) {
          if (isAnchor) bCols.push(0.18, 0.86, 0.78);
          else bCols.push(0.98, 0.68, 0.22);
        } else if (isV2) {
          if (isAnchor) bCols.push(0.05, 0.50, 0.46);
          else bCols.push(0.75, 0.36, 0.04);
        } else {
          if (isAnchor) bCols.push(0.28, 0.82, 1.0);
          else bCols.push(0.96, 0.68, 0.2);
        }
      }
    }
    const bpGeo = new THREE.BufferGeometry();
    bpGeo.setAttribute('position', new THREE.Float32BufferAttribute(bPts, 3));
    bpGeo.setAttribute('color', new THREE.Float32BufferAttribute(bCols, 3));
    bevPointMat = new THREE.PointsMaterial({
      size: isV4 || isModernStudio ? 2.9 : 2.5,
      sizeAttenuation: false,
      vertexColors: true,
      transparent: true,
      opacity: 0,
    });
    const bpObj = new THREE.Points(bpGeo, bevPointMat);
    bpObj.renderOrder = 10;
    bevGroup.add(bpObj);
    disposables.push(bpGeo, bevPointMat);
  }

  function indexLoadedGltfScene(root) {
    root.updateMatrixWorld(true);
    const boxTmp = new THREE.Box3();
    const centerTmp = new THREE.Vector3();

    const nameToChannel = new Map(NUSCENES_CAMERA_CHANNELS.map((c) => [c.nodeName, c.channel]));

    const isUnderNodeNamed = (node, targetName) => {
      let cur = node;
      while (cur) {
        if (cur.name === targetName) return true;
        cur = cur.parent;
      }
      return false;
    };

    const isGlassNode = (node) => {
      const matName = `${node.material?.name || ''} ${node.name || ''}`.toLowerCase();
      return matName.includes('glass') || matName.includes('windshield') || matName.includes('window');
    };

    root.traverse((node) => {
      if (node.isMesh) {
        node.castShadow = true;
        node.receiveShadow = true;
        const underScan = isUnderNodeNamed(node, 'scan_layer');
        const underCamMount = Array.from(nameToChannel.keys()).some((cname) => isUnderNodeNamed(node, cname));
        if (!underScan) {
          vehicleMeshes.push(node);
          if (underCamMount) {
            cameraLensMeshes.add(node);
          } else {
            egoOccluders.push(node);
          }
          if (isV4 && !carLookResult) {
            if (isGlassNode(node)) {
              vehicleGlassMeshes.push(node);
              node.renderOrder = 3;
              if (node.material) node.material.depthWrite = true;
            } else {
              node.renderOrder = 0;
              if (node.material) node.material.depthWrite = true;
            }
          }
        }
        if (node.material) {
          if (!carLookResult) {
            node.material.envMapIntensity = isV4 ? 1.15 : isV3 ? 1.25 : isV2 ? 1.32 : 1.28;
          }
          disposables.push(node.material);
        }
        if (node.geometry) {
          if (!node.geometry.boundingBox) node.geometry.computeBoundingBox();
          disposables.push(node.geometry);
        }
      }
      if (node.name) {
        partNodes.set(node.name, node);
        restTransforms.set(node.name, {
          position: node.position.clone(),
          quaternion: node.quaternion.clone(),
          scale: node.scale.clone(),
        });
        boxTmp.setFromObject(node);
        if (!boxTmp.isEmpty()) {
          boxTmp.getCenter(centerTmp);
          partCentersRest.set(node.name, [centerTmp.x, centerTmp.y, centerTmp.z]);
        }

        const matchedChannel = nameToChannel.get(node.name);
        if (matchedChannel) {
          cameraMountNodes.set(matchedChannel, node);
          const targets = [];
          node.traverse((sub) => {
            if (sub.isMesh && sub.material) {
              const baseMat = sub.material;
              const highlightMat = baseMat.clone();
              if (highlightMat.emissive) {
                highlightMat.emissive.setHex(isV4 || isV3 ? 0x2dd4bf : 0x0d9488);
                highlightMat.emissiveIntensity = isV4 || isV3 ? 0.85 : 0.72;
              }
              disposables.push(highlightMat);
              targets.push({ mesh: sub, baseMat, highlightMat });
            }
          });
          cameraHighlightTargets.set(matchedChannel, targets);
        }
      }
    });

    // Anchor LiDAR sweep at actual scan_layer / roof_lidar LiDAR optical center when present
    const lidarHousing = partNodes.get('scan_layer') || partNodes.get('lidar_housing') || partNodes.get('roof_lidar');
    if (lidarHousing) {
      boxTmp.setFromObject(lidarHousing);
      if (!boxTmp.isEmpty()) {
        boxTmp.getCenter(centerTmp);
        lidarEmitterRest = [centerTmp.x, centerTmp.y, centerTmp.z];
      }
    }

    if (isV4 && urbanStreet) {
      if (!carLookResult) {
        urbanStreet.attachVehicleGlassMaterials(root);
      } else if (Array.isArray(carLookResult.glassMeshes)) {
        // Glass renders at renderOrder = 3 (after opaque cabin at 0): enable depthWrite so
        // far-side sensor points/rays at renderOrder >= 5 cannot bleed through cabin windows!
        for (const gm of carLookResult.glassMeshes) {
          if (gm?.material) gm.material.depthWrite = true;
        }
      }
      const bvhEgoList = carLookResult
        ? [...carLookResult.egoOccluders, ...(carLookResult.glassMeshes || [])]
        : egoOccluders;
      occlusionBvh = buildOcclusionBvh(THREE, bvhEgoList, urbanStreet.streetOccluders, cameraLensMeshes);
      occludedLidarData = computeOccludedLidarData(occlusionBvh, lidarEmitterRest);
      if (scanPointsObj && occludedLidarData.pts.length > 0) {
        const ptGeo = new THREE.BufferGeometry();
        ptGeo.setAttribute('position', new THREE.Float32BufferAttribute(occludedLidarData.pts, 3));
        ptGeo.setAttribute('color', new THREE.Float32BufferAttribute(occludedLidarData.cols, 3));
        if (scanPointsObj.geometry) scanPointsObj.geometry.dispose();
        scanPointsObj.geometry = ptGeo;
        scanPointBaseColors = new Float32Array(occludedLidarData.cols);
        scanPointAngles = new Float32Array(occludedLidarData.angles);
        disposables.push(ptGeo);
      }
      occludedFrustumCache.clear();
      builtFrustumChannel = null;
      rebuildFrustumGeometryForChannel(state.selectedCameraChannel);
    }

    applySelectedCameraHighlight(state.selectedCameraChannel);
  }

  async function initAfterFirstPaint() {
    if (state.disposed || !stageEl) return;
    if (!state.webglSupported) {
      activateFallback('webgl_unavailable');
      return;
    }

    const loadStart = performance.now();
    try {
      const [threeMod, loaderMod, envMod, loadedCarLookMod] = await Promise.all([
        import('../../vendor/three/three.module.js'),
        import('../../vendor/three/GLTFLoader.js'),
        import('../../vendor/three/RoomEnvironment.js'),
        isV4 ? import('./vf9_car_look_v4.js').catch(() => null) : Promise.resolve(null),
      ]);
      if (state.disposed) return;

      carLookMod = loadedCarLookMod;
      THREE = threeMod;
      _yAxis = new THREE.Vector3(0, 1, 0);
      _tmpQuat = new THREE.Quaternion();
      _camPos = new THREE.Vector3();
      _camTarget = new THREE.Vector3();
      _camForward = new THREE.Vector3();
      _camRight = new THREE.Vector3();
      _camUp = new THREE.Vector3();
      _tmpVecA = new THREE.Vector3();
      _tmpVecB = new THREE.Vector3();
      const { GLTFLoader } = loaderMod;
      const { RoomEnvironment } = envMod;
      options._RoomEnvironmentClass = RoomEnvironment;

      if (isV4 && carLookMod?.VF9_V4_HERO_CAMERA_CONFIG) {
        const cfg = carLookMod.VF9_V4_HERO_CAMERA_CONFIG;
        if (Array.isArray(cfg.keyframes) && cfg.keyframes.length >= 2) {
          v4Keyframes = cfg.keyframes;
        } else if (cfg.pos && cfg.target) {
          v4Keyframes = [
            {
              p: 0.0,
              pos: cfg.pos,
              target: cfg.target,
              fov: cfg.fov || 35,
              shift: cfg.shift ?? 1.26,
            },
            ...CAMERA_KEYFRAMES_V4.slice(1),
          ];
        }
      }

      canvas = doc.createElement('canvas');
      canvas.className = 'vf9-webgl-canvas';
      canvas.setAttribute('aria-hidden', 'true');
      stageEl.appendChild(canvas);

      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: isModernStudio,
        powerPreference: 'high-performance',
      });
      renderer.setPixelRatio(Math.min(win?.devicePixelRatio || 1, maxDpr));
      renderer.toneMapping = isV4 ? THREE.NeutralToneMapping : THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = isV4 ? 0.98 : isV3 ? 1.12 : isV2 ? 1.06 : 1.08;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;

      const rect = stageEl.getBoundingClientRect();
      const w = Math.max(1, Math.round(rect.width || win?.innerWidth || 1280));
      const h = Math.max(1, Math.round(rect.height || win?.innerHeight || 720));
      renderer.setSize(w, h, false);

      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(isV4 ? 35 : isModernStudio ? 36 : 38, w / h, 0.1, 180);

      buildStudioEnvironmentAndOverlays();

      const resp = await fetch(glbUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${glbUrl}`);
      const buffer = await resp.arrayBuffer();
      if (state.disposed) return;
      state.glbBytes = buffer.byteLength;

      const gltf = await new Promise((resolve, reject) => {
        const loader = new GLTFLoader();
        loader.parse(buffer, '/home/assets/vf9/', resolve, reject);
      });
      if (state.disposed) {
        disposeModel(gltf.scene);
        return;
      }

      vf9Root = gltf.scene;
      if (isV4 && typeof carLookMod?.applyVf9V4CarLook === 'function') {
        carLookResult = carLookMod.applyVf9V4CarLook(vf9Root, THREE, { envMapIntensity: 1.15 });
        if (Array.isArray(carLookResult?.disposables)) {
          disposables.push(...carLookResult.disposables);
        }
      }
      indexLoadedGltfScene(vf9Root);
      scene.add(vf9Root);
      state.glbLoaded = true;
      state.loadMs = Number((performance.now() - loadStart).toFixed(2));

      if (fallbackEl) fallbackEl.hidden = true;
      stickyEl?.classList.add('is-webgl-ready');

      const onContextLost = (ev) => {
        ev.preventDefault();
        stopLoopRaf();
        activateFallback('webglcontextlost');
      };
      canvas.addEventListener('webglcontextlost', onContextLost, false);
      cleanups.push(() => canvas?.removeEventListener('webglcontextlost', onContextLost, false));

      const currentP = state.rawProgress > 0 ? state.rawProgress : computeScrollProgress();
      applyProgressInternal(currentP, { render: true });
    } catch {
      if (!state.disposed) {
        activateFallback('glb_load_failed');
      }
    }
  }

  function scheduleLazyInit() {
    if (options.immediateLoad) {
      initAfterFirstPaint();
      return;
    }
    if (win && typeof win.requestAnimationFrame === 'function') {
      initRafId = win.requestAnimationFrame(() => {
        initRafId = null;
        initTimerId = win.setTimeout(() => {
          initTimerId = null;
          initAfterFirstPaint();
        }, 0);
      });
    } else {
      initAfterFirstPaint();
    }
  }

  function scrollToBeat(idx, opts = {}) {
    const targetIdx = Math.max(0, Math.min(4, Math.round(Number(idx) || 0)));
    const targetP = BEAT_TARGET_PROGRESS[targetIdx];
    const useSmooth = Boolean(opts.smooth) && !state.reducedMotion;

    if (trackEl && win) {
      const rect = trackEl.getBoundingClientRect();
      const topOffset = 56;
      const stageH = stickyEl ? stickyEl.getBoundingClientRect().height : Math.max(1, win.innerHeight - topOffset);
      const scrollable = Math.max(0, rect.height - stageH);
      if (scrollable > 10) {
        const docTrackTop = win.scrollY + rect.top;
        const targetScrollY = Math.max(0, docTrackTop - topOffset + targetP * scrollable);
        win.scrollTo({
          top: targetScrollY,
          behavior: useSmooth ? 'smooth' : 'auto',
        });
      }
    }

    if (statusEl) delete statusEl.dataset.checkpointLocked;
    state.checkpointPreview = false;
    applyProgressInternal(targetP, { render: true });
    return targetIdx;
  }

  function setProgress(p) {
    if (statusEl) delete statusEl.dataset.checkpointLocked;
    state.checkpointPreview = false;
    applyProgressInternal(p, { render: true });
    return state.progress;
  }

  function selectCameraChannel(channel) {
    const spec = getNuScenesCameraSpec(channel);
    state.selectedCameraChannel = spec.channel;
    if (THREE && state.glbLoaded) {
      applySelectedCameraHighlight(spec.channel);
      rebuildFrustumGeometryForChannel(spec.channel);
      updateCameraFrustumVisual(state.progress);
      renderFrameNow();
    }
    syncDomState();
    return spec.channel;
  }

  function getCameraRigState() {
    const frustumVisible = Boolean(THREE && state.glbLoaded && isCameraFrustumVisibleAt(state.progress));
    const cameras = NUSCENES_CAMERA_CHANNELS.map((spec) => {
      const node = cameraMountNodes.get(spec.channel) || null;
      const theta = (spec.yawDeg * Math.PI) / 180;
      const worldDirection = [
        Number(Math.cos(theta).toFixed(6)),
        0,
        Number((-Math.sin(theta)).toFixed(6)),
      ];
      let worldPosition = [0, 0, 0];
      if (node && THREE) {
        node.updateWorldMatrix(true, false);
        node.getWorldPosition(_tmpVecB);
        worldPosition = [
          Number(_tmpVecB.x.toFixed(4)),
          Number(_tmpVecB.y.toFixed(4)),
          Number(_tmpVecB.z.toFixed(4)),
        ];
      }
      return {
        channel: spec.channel,
        nodeName: spec.nodeName,
        found: Boolean(node),
        egoYawDeg: spec.yawDeg,
        hfovDeg: spec.hfovDeg,
        vfovDeg: spec.vfovDeg,
        worldDirection,
        worldPosition,
        selected: spec.channel === state.selectedCameraChannel,
        frustumVisible: frustumVisible && spec.channel === state.selectedCameraChannel,
        spinning: false,
      };
    });

    return {
      activeChannel: state.selectedCameraChannel,
      spinning: false,
      lidarEmitsSweep: true,
      frustumVisibleCount: frustumVisible ? 1 : 0,
      cameras,
    };
  }

  function getHeroVehicleBoundsPx() {
    if (!THREE || !camera || !stageEl || !vf9Root || !state.glbLoaded) {
      return null;
    }
    const rect = stageEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    camera.updateMatrixWorld(true);
    vf9Root.updateMatrixWorld(true);

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const mesh of vehicleMeshes) {
      if (!mesh.visible || !mesh.geometry) continue;
      const posAttr = mesh.geometry.getAttribute('position');
      if (!posAttr || posAttr.count === 0) continue;
      const stride = Math.max(1, Math.floor(posAttr.count / 180));
      for (let i = 0; i < posAttr.count; i += stride) {
        _tmpVecA.fromBufferAttribute(posAttr, i).applyMatrix4(mesh.matrixWorld).project(camera);
        if (_tmpVecA.z < -1 || _tmpVecA.z > 1) continue;
        const px = rect.left + (_tmpVecA.x * 0.5 + 0.5) * rect.width;
        const py = rect.top + (-_tmpVecA.y * 0.5 + 0.5) * rect.height;
        if (px < minX) minX = px;
        if (py < minY) minY = py;
        if (px > maxX) maxX = px;
        if (py > maxY) maxY = py;
      }
    }

    if (!Number.isFinite(minX)) return null;
    const rMinX = Number(minX.toFixed(1));
    const rMinY = Number(minY.toFixed(1));
    const rMaxX = Number(maxX.toFixed(1));
    const rMaxY = Number(maxY.toFixed(1));
    const vw = win?.innerWidth || rect.width;
    const vh = win?.innerHeight || rect.height;

    return {
      minX: rMinX,
      minY: rMinY,
      maxX: rMaxX,
      maxY: rMaxY,
      width: Number((rMaxX - rMinX).toFixed(1)),
      height: Number((rMaxY - rMinY).toFixed(1)),
      bounds: [rMinX, rMinY, rMaxX, rMaxY],
      viewportWidth: vw,
      viewportHeight: vh,
      inViewport: rMinX >= 0 && rMinY >= 0 && rMaxX <= vw && rMaxY <= vh,
    };
  }

  function setVisible(isVisible) {
    state.visible = Boolean(isVisible);
    if (!state.visible) {
      stopLoopRaf();
      cancelSingleRaf();
      return;
    }
    if (renderer && camera && stageEl) {
      const rect = stageEl.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        renderer.setSize(Math.round(rect.width), Math.round(rect.height), false);
        updateCamera(state.progress);
      }
    }
    syncDomState();
    renderFrameNow();
    startLoopIfNeeded();
  }

  function getPartTransforms() {
    const out = {};
    for (const name of PART_NAMES) {
      const node = partNodes.get(name);
      const rest = restTransforms.get(name);
      if (!node || !rest) {
        out[name] = {
          found: false,
          restPosition: [0, 0, 0],
          currentPosition: [0, 0, 0],
          offset: [0, 0, 0],
          offsetM: 0,
          rotDeg: 0,
        };
        continue;
      }
      const dx = Number((node.position.x - rest.position.x).toFixed(6));
      const dy = Number((node.position.y - rest.position.y).toFixed(6));
      const dz = Number((node.position.z - rest.position.z).toFixed(6));
      const offsetM = Number(Math.hypot(dx, dy, dz).toFixed(6));
      const rotRad = node.quaternion.angleTo(rest.quaternion);
      out[name] = {
        found: true,
        restPosition: [
          Number(rest.position.x.toFixed(6)),
          Number(rest.position.y.toFixed(6)),
          Number(rest.position.z.toFixed(6)),
        ],
        currentPosition: [
          Number(node.position.x.toFixed(6)),
          Number(node.position.y.toFixed(6)),
          Number(node.position.z.toFixed(6)),
        ],
        offset: [dx, dy, dz],
        offsetM,
        rotDeg: Number(((rotRad * 180) / Math.PI).toFixed(3)),
      };
    }
    return out;
  }

  function getPerfMetrics() {
    return {
      glbBytes: state.glbBytes,
      loadMs: state.loadMs,
      frameCount: state.renderCount,
      frameTimesMs: [...state.frameTimesMs],
      p50Ms: percentile(state.frameTimesMs, 0.5),
      p95Ms: percentile(state.frameTimesMs, 0.95),
      idleRafActive: loopRafId !== null || singleRafId !== null,
    };
  }

  function getState() {
    const transforms = getPartTransforms();
    let maxPartOffset = 0;
    for (const key of REQUIRED_TRANSFORM_KEYS) {
      if (transforms[key]?.offsetM > maxPartOffset) {
        maxPartOffset = transforms[key].offsetM;
      }
    }
    return {
      heroVariant: state.heroVariant,
      progress: Number(state.progress.toFixed(4)),
      rawProgress: Number(state.rawProgress.toFixed(4)),
      activeBeat: state.activeBeat,
      activeCheckpoint: state.activeCheckpoint,
      selectedCameraChannel: state.selectedCameraChannel,
      sensorLayerMode: state.sensorLayerMode,
      wetness: Number(state.wetness.toFixed(4)),
      weatherOverride: state.weatherOverride,
      cameraViewPreset: state.cameraViewPresetName,
      lidarAzimuthDeg: state.lidarAzimuthOverrideRad !== null
        ? Number(((state.lidarAzimuthOverrideRad * 180) / Math.PI).toFixed(2))
        : Number(((state.sweepAngle * 180) / Math.PI).toFixed(2)),
      explodeFactor: Number(state.explodeFactor.toFixed(4)),
      maxPartOffset: Number(maxPartOffset.toFixed(6)),
      visible: state.visible,
      webglSupported: state.webglSupported,
      glbLoaded: state.glbLoaded,
      glbFailed: state.glbFailed,
      reducedMotion: state.reducedMotion,
      pausedOffscreen: state.pausedOffscreen,
      idleRafActive: loopRafId !== null || singleRafId !== null,
      renderCount: state.renderCount,
      disposed: state.disposed,
    };
  }

  function setSensorLayerMode(mode) {
    const normalized =
      mode === 'lidar' || mode === 'camera' || mode === 'none' ? mode : 'both';
    state.sensorLayerMode = normalized;
    if (THREE && state.glbLoaded) {
      updateLidarSweepVisual(state.progress);
      updateCameraFrustumVisual(state.progress);
      renderFrameNow();
    }
    syncDomState();
    return normalized;
  }

  function setLidarAzimuthDeg(deg) {
    if (deg === null || deg === undefined) {
      state.lidarAzimuthOverrideRad = null;
      if (THREE && state.glbLoaded) {
        updateLidarSweepVisual(state.progress);
        renderFrameNow();
        startLoopIfNeeded();
      }
      return null;
    }
    const rad = (Number(deg) * Math.PI) / 180;
    state.lidarAzimuthOverrideRad = Number.isFinite(rad) ? rad : 0;
    state.sweepAngle = state.lidarAzimuthOverrideRad;
    stopLoopRaf();
    if (THREE && state.glbLoaded) {
      updateLidarSweepVisual(state.progress);
      renderFrameNow();
    }
    return Number(deg);
  }

  function setCameraViewPreset(presetOrCustom) {
    if (!presetOrCustom) {
      state.cameraViewPreset = null;
      state.cameraViewPresetName = null;
    } else if (typeof presetOrCustom === 'string') {
      const found = CAMERA_VIEW_PRESETS_V4[presetOrCustom] || null;
      state.cameraViewPreset = found ? { ...found } : null;
      state.cameraViewPresetName = found ? presetOrCustom : null;
    } else if (presetOrCustom.pos && presetOrCustom.target) {
      state.cameraViewPreset = {
        pos: [...presetOrCustom.pos],
        target: [...presetOrCustom.target],
        fov: Number(presetOrCustom.fov) || 38,
      };
      state.cameraViewPresetName = 'custom';
    }
    if (THREE && state.glbLoaded) {
      updateCamera(state.progress);
      updateLidarSweepVisual(state.progress);
      updateCameraFrustumVisual(state.progress);
      renderFrameNow();
    }
    return state.cameraViewPresetName;
  }

  function setWeatherOverride(mode) {
    state.weatherOverride = mode === 'dry' || mode === 'wet' ? mode : null;
    if (THREE && state.glbLoaded && isV4 && urbanStreet) {
      state.wetness = urbanStreet.updateWeather(state.progress, {
        reducedMotion: state.reducedMotion,
        weatherOverride: state.weatherOverride,
      });
      if (carLookResult && typeof carLookResult.setWetness === 'function') {
        carLookResult.setWetness(state.wetness);
      }
      renderFrameNow();
    }
    return state.weatherOverride;
  }

  function getSensorOcclusionDiagnostics() {
    const camDiag = occludedFrustumCache.get(state.selectedCameraChannel)?.diagnostics || null;
    const lidarDiag = occludedLidarData?.diagnostics || null;
    return {
      heroVariant: state.heroVariant,
      bvhTotalTris: occlusionBvh?.totalTris || 0,
      sensorLayerMode: state.sensorLayerMode,
      selectedCameraChannel: state.selectedCameraChannel,
      cameraOcclusion: camDiag,
      lidarOcclusion: lidarDiag,
      weather: urbanStreet ? urbanStreet.getWeatherState() : null,
    };
  }

  // Event Listeners
  if (win) {
    const onScroll = () => {
      if (!state.visible || state.disposed) return;
      state.playingCycle = false;
      state.checkpointPreview = false;
      if (statusEl && performance.now() > lockCheckpointStatusUntil) {
        delete statusEl.dataset.checkpointLocked;
      }
      const nextP = computeScrollProgress();
      applyProgressInternal(nextP, { render: false });
      scheduleSingleFrame();
    };
    win.addEventListener('scroll', onScroll, { passive: true });
    cleanups.push(() => win.removeEventListener('scroll', onScroll));

    const onResize = () => {
      if (!renderer || !stageEl || state.disposed) return;
      const rect = stageEl.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        renderer.setSize(Math.round(rect.width), Math.round(rect.height), false);
        updateCamera(state.progress);
        scheduleSingleFrame();
      }
    };
    win.addEventListener('resize', onResize, { passive: true });
    cleanups.push(() => win.removeEventListener('resize', onResize));
  }

  if (doc) {
    const onVisChange = () => {
      if (doc.hidden) {
        stopLoopRaf();
        cancelSingleRaf();
      } else if (state.visible) {
        scheduleSingleFrame();
        startLoopIfNeeded();
      }
    };
    doc.addEventListener('visibilitychange', onVisChange);
    cleanups.push(() => doc.removeEventListener('visibilitychange', onVisChange));
  }

  if (motionQuery && typeof motionQuery.addEventListener === 'function') {
    const onMotionChange = (ev) => {
      state.reducedMotion = ev.matches;
      if (ev.matches) {
        state.playingCycle = false;
        stopLoopRaf();
      }
      applyProgressInternal(state.rawProgress, { render: true });
    };
    motionQuery.addEventListener('change', onMotionChange);
    cleanups.push(() => motionQuery.removeEventListener('change', onMotionChange));
  }

  for (const btn of railButtons) {
    const onClick = () => {
      state.playingCycle = false;
      scrollToBeat(Number(btn.dataset.beatIndex), { smooth: true });
    };
    btn.addEventListener('click', onClick);
    cleanups.push(() => btn.removeEventListener('click', onClick));
  }

  for (const btn of frameButtonEls) {
    const onClick = () => {
      const f = Number(btn.dataset.heroFrame);
      state.activeCheckpoint = f === 2 || f === 4 ? f : 0;
      state.checkpointPreview = true;
      state.playingCycle = false;
      lockCheckpointStatusUntil = performance.now() + 300;
      if (statusEl) {
        statusEl.dataset.checkpointLocked = '1';
        statusEl.textContent = CHECKPOINT_STATUS_TEXT[state.activeCheckpoint] || CHECKPOINT_STATUS_TEXT[0];
      }
      applyProgressInternal(state.progress, { render: true });
    };
    btn.addEventListener('click', onClick);
    cleanups.push(() => btn.removeEventListener('click', onClick));
  }

  for (const btn of camButtonEls) {
    const onClick = () => {
      const ch = btn.dataset.camChannel;
      if (ch) selectCameraChannel(ch);
    };
    btn.addEventListener('click', onClick);
    cleanups.push(() => btn.removeEventListener('click', onClick));
  }

  for (const btn of sensorLayerButtonEls) {
    const onClick = () => {
      const mode = btn.dataset.sensorLayer;
      if (mode) setSensorLayerMode(mode);
    };
    btn.addEventListener('click', onClick);
    cleanups.push(() => btn.removeEventListener('click', onClick));
  }

  if (playButtonEl) {
    const onPlayToggle = () => {
      if (state.reducedMotion) return;
      state.playingCycle = !state.playingCycle;
      syncDomState();
      startLoopIfNeeded();
    };
    playButtonEl.addEventListener('click', onPlayToggle);
    cleanups.push(() => playButtonEl.removeEventListener('click', onPlayToggle));
  }

  if (stageEl && typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver((entries) => {
      if (!renderer || !camera || state.disposed) return;
      for (const entry of entries) {
        const w = Math.max(1, Math.round(entry.contentRect.width));
        const h = Math.max(1, Math.round(entry.contentRect.height));
        renderer.setSize(w, h, false);
        updateCamera(state.progress);
        scheduleSingleFrame();
      }
    });
    resizeObserver.observe(stageEl);
  }

  if (trackEl && typeof IntersectionObserver !== 'undefined') {
    intersectionObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          state.pausedOffscreen = !entry.isIntersecting || entry.intersectionRatio <= 0;
          if (state.pausedOffscreen) {
            stopLoopRaf();
            cancelSingleRaf();
          } else if (state.visible) {
            startLoopIfNeeded();
          }
        }
      },
      { threshold: [0, 0.02] }
    );
    intersectionObserver.observe(trackEl);
  }

  if (projectHomeEl && typeof MutationObserver !== 'undefined') {
    homeObserver = new MutationObserver(() => {
      setVisible(!projectHomeEl.hidden);
    });
    homeObserver.observe(projectHomeEl, { attributes: true, attributeFilter: ['hidden'] });
  }

  syncDomState();
  if (!state.webglSupported) {
    activateFallback('webgl_unavailable');
  } else {
    scheduleLazyInit();
  }

  const api = {
    setProgress,
    scrollToBeat,
    selectCameraChannel,
    setSensorLayerMode,
    setVisible,
    getState,
    getCameraRigState,
    getHeroVehicleBoundsPx,
    getPartTransforms,
    getPerfMetrics,
    destroy() {
      if (state.disposed) return;
      state.disposed = true;
      stopLoopRaf();
      cancelSingleRaf();
      if (initRafId !== null && win) win.cancelAnimationFrame(initRafId);
      if (initTimerId !== null && win) win.clearTimeout(initTimerId);
      for (const fn of cleanups) fn();
      if (resizeObserver) resizeObserver.disconnect();
      if (intersectionObserver) intersectionObserver.disconnect();
      if (homeObserver) homeObserver.disconnect();
      disposeModel(vf9Root);
      if (urbanStreet) urbanStreet.dispose();
      for (const d of disposables) {
        if (d && typeof d.dispose === 'function') d.dispose();
      }
      if (camFrustumWedgeMesh?.geometry) camFrustumWedgeMesh.geometry.dispose();
      if (camFrustumEdgesObj?.geometry) camFrustumEdgesObj.geometry.dispose();
      if (camFootprintFillMesh?.geometry) camFootprintFillMesh.geometry.dispose();
      if (camFootprintObj?.geometry) camFootprintObj.geometry.dispose();
      if (envRT) envRT.dispose();
      if (v4DryEnvRT) v4DryEnvRT.dispose();
      if (v4WetEnvRT) v4WetEnvRT.dispose();
      if (pmremGenerator) pmremGenerator.dispose();
      if (renderer) {
        renderer.dispose();
        renderer.forceContextLoss();
        if (canvas && canvas.parentNode) canvas.parentNode.removeChild(canvas);
      }
      if (win && win.__vf9Hero === api) {
        delete win.__vf9Hero;
      }
      if (win && win.__vf9HeroDebug === debugApi) {
        delete win.__vf9HeroDebug;
      }
    },
  };

  const debugApi = {
    getState,
    setSensorLayerMode,
    setLidarAzimuthDeg,
    setCameraViewPreset,
    setWeatherOverride,
    getSensorOcclusionDiagnostics,
  };

  if (win) {
    win.__vf9Hero = api;
    win.__vf9HeroDebug = debugApi;
  }

  return api;
}
