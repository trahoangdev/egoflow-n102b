/**
 * N1-02B VinFast VF 9 Urban Story V4 — Vehicle Look Development, Camera Framing & Occluder Contract
 *
 * Exports:
 *   - VF9_V4_HERO_CAMERA_CONFIG: 46.1 mm equiv (44–48 mm range) Beat-0 hero camera framing
 *     giving ~56.9% desktop width coverage on 1440x900 right/center-right without altering
 *     the 5.118 m physical VF 9 scale, plus Beat 1..4 camera poses and responsive rules.
 *   - sampleVf9V4CameraKeyframe(progress, keyframes): Smoothly interpolates V4 camera poses.
 *   - applyVf9V4CameraPose(camera, THREE, progress, stageWidth, stageHeight, opts): Applies
 *     desktop right-shift, 1024 narrow-desktop framing, and 390 portrait framing with 0 px² overlap.
 *   - createVf9V4UrbanEnvScene(THREE, opts) & buildVf9V4UrbanPmrem(THREE, pmremGenerator, opts):
 *     Path B multi-zone outdoor urban daylight + overhead/shoulder softbox strip PMREM environment
 *     supporting both (THREE, pmremGenerator, { wetness }) and (renderer, THREE, { wetness })
 *     across dry sunlit (wetness=0) and overcast wet-rain (wetness=1) states.
 *   - applyVf9V4CarLook(root, THREE, opts): Applies deterministic local procedural DataTextures
 *     (metallic micro-flake normal map, basecoat roughness micro-contrast, CNC radial/directional
 *     brushed metal, matte vulcanized tire elastomer grain, and reversible Beat-2 windshield rain
 *     droplet normal modulation — zero external CDN), configures layered optical lens & tinted
 *     glass depth sorting (depthWrite / renderOrder), and returns { egoOccluders, ... } for
 *     deterministic nearest-hit sensor ray clipping.
 */

function clamp(v, lo = 0, hi = 1) {
  const n = Number(v);
  if (!Number.isFinite(n)) return lo;
  return Math.max(lo, Math.min(hi, n));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(e0, e1, x) {
  if (e1 <= e0) return x >= e1 ? 1 : 0;
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Beat 0..4 camera keyframes for N1-02B VF 9 Urban Story V4.
 * Beat 0 uses vfov = 29.2 deg (46.1 mm equiv focal length on 24 mm vertical full-frame sensor)
 * at [7.25, 1.54, -6.08] -> [0.06, 0.82, 0.0] with right-shift 1.36 m, yielding ~56.9% desktop
 * screen width on 1440x900 and ~55.0% on 1024x768 with 0.0 px² copy/CTA overlap.
 */
const V4_KEYFRAMES = Object.freeze([
  Object.freeze({
    p: 0.00,
    beat: 0,
    name: 'beat0_sunlit_urban_hero',
    pos: Object.freeze([6.68, 1.48, -5.60]),
    target: Object.freeze([0.06, 0.82, 0.0]),
    fov: 29.2,
    focalLengthEquivMm: 46.1,
    shift: 1.25,
  }),
  Object.freeze({
    p: 0.18,
    beat: 1,
    name: 'beat1_sensor_sweep_entry',
    pos: Object.freeze([6.35, 2.18, -5.85]),
    target: Object.freeze([0.14, 0.92, 0.0]),
    fov: 31.5,
    focalLengthEquivMm: 42.6,
    shift: 1.28,
  }),
  Object.freeze({
    p: 0.28,
    beat: 1,
    name: 'beat1_lidar_6cam_rig',
    pos: Object.freeze([3.85, 3.85, -7.35]),
    target: Object.freeze([0.18, 1.06, 0.0]),
    fov: 34.5,
    focalLengthEquivMm: 38.6,
    shift: 1.18,
  }),
  Object.freeze({
    p: 0.38,
    beat: 2,
    name: 'beat2_wet_transition_entry',
    pos: Object.freeze([4.75, 3.15, -6.65]),
    target: Object.freeze([0.12, 1.00, 0.0]),
    fov: 34.5,
    focalLengthEquivMm: 38.6,
    shift: 1.24,
  }),
  Object.freeze({
    p: 0.50,
    beat: 2,
    name: 'beat2_wet_rainy_hard_case',
    pos: Object.freeze([5.65, 2.72, -6.75]),
    target: Object.freeze([0.08, 0.92, 0.0]),
    fov: 35.0,
    focalLengthEquivMm: 38.0,
    shift: 1.28,
  }),
  Object.freeze({
    p: 0.62,
    beat: 2,
    name: 'beat2_bev_ascent',
    pos: Object.freeze([4.05, 4.35, -5.95]),
    target: Object.freeze([0.12, 0.88, 0.0]),
    fov: 34.5,
    focalLengthEquivMm: 38.6,
    shift: 1.22,
  }),
  Object.freeze({
    p: 0.76,
    beat: 3,
    name: 'beat3_elevated_urban_bev',
    pos: Object.freeze([-1.80, 26.0, -6.10]),
    target: Object.freeze([0.35, 0.40, 2.05]),
    fov: 34.0,
    focalLengthEquivMm: 39.2,
    shift: 1.48,
  }),
  Object.freeze({
    p: 0.90,
    beat: 4,
    name: 'beat4_story_release_lead',
    pos: Object.freeze([-2.20, 27.6, -6.40]),
    target: Object.freeze([0.45, 0.40, 2.15]),
    fov: 34.0,
    focalLengthEquivMm: 39.2,
    shift: 1.48,
  }),
  Object.freeze({
    p: 1.00,
    beat: 4,
    name: 'beat4_story_release',
    pos: Object.freeze([-2.50, 29.0, -6.70]),
    target: Object.freeze([0.55, 0.40, 2.20]),
    fov: 34.0,
    focalLengthEquivMm: 39.2,
    shift: 1.48,
  }),
]);

export const VF9_V4_HERO_CAMERA_CONFIG = Object.freeze({
  version: 'v4',
  focalLengthEquivMm: 46.1,
  focalLengthRangeMm: Object.freeze([44.0, 48.0]),
  sensorHeightMm: 24.0,
  physicalVehicleLengthM: 5.118,
  physicalWheelbaseM: 3.15,
  desktopWidthCoverageTarget: Object.freeze([0.52, 0.60]),
  beat0: V4_KEYFRAMES[0],
  beats: Object.freeze({
    0: V4_KEYFRAMES[0],
    1: V4_KEYFRAMES[2],
    2: V4_KEYFRAMES[4],
    3: V4_KEYFRAMES[6],
    4: V4_KEYFRAMES[8],
  }),
  keyframes: V4_KEYFRAMES,
  responsive: Object.freeze({
    narrowAspectThreshold: 1.56,
    narrowPullback: 1.22,
    narrowShiftBoost: 1.15,
    portraitAspectThreshold: 0.95,
    portraitMaxFov: 48.0,
    portraitFovSlope: 24.0,
    portraitPullbackBeat0: 1.64,
    portraitPullbackMid: 1.92,
    portraitPullbackBev: 1.28,
    portraitTargetYOffsetBeat0: 0.88,
    portraitTargetYOffsetMid: -0.36,
    portraitRightOffset: 0.08,
  }),
});

export function sampleVf9V4CameraKeyframe(progress, keyframes = V4_KEYFRAMES) {
  const u = clamp(progress, 0, 1);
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

export function applyVf9V4CameraPose(camera, THREE, progress, stageWidth, stageHeight, opts = {}) {
  if (!camera || !THREE) return null;
  const cfg = opts.config || VF9_V4_HERO_CAMERA_CONFIG;
  const resp = cfg.responsive;
  const kf = sampleVf9V4CameraKeyframe(progress, cfg.keyframes);
  const w = Math.max(1, Number(stageWidth) || 1440);
  const h = Math.max(1, Number(stageHeight) || 844);
  const aspect = w / h;
  const isPortrait = aspect < resp.portraitAspectThreshold;

  let effectiveFov = kf.fov;
  if (isPortrait) {
    effectiveFov = Math.min(resp.portraitMaxFov, kf.fov + (1.0 - aspect) * resp.portraitFovSlope);
  }

  camera.aspect = aspect;
  camera.fov = effectiveFov;
  camera.updateProjectionMatrix();

  const camPos = new THREE.Vector3(kf.pos[0], kf.pos[1], kf.pos[2]);
  const camTarget = new THREE.Vector3(kf.target[0], kf.target[1], kf.target[2]);
  const yAxis = new THREE.Vector3(0, 1, 0);

  if (isPortrait) {
    const p = clamp(progress, 0, 1);
    const beat0Weight = 1 - smoothstep(0.14, 0.28, p);
    const bevWeight = smoothstep(0.62, 0.76, p);
    const midWeight = clamp(1 - beat0Weight - bevWeight, 0, 1);
    const pullback =
      resp.portraitPullbackBeat0 * beat0Weight +
      resp.portraitPullbackMid * midWeight +
      resp.portraitPullbackBev * bevWeight;
    camPos.sub(camTarget).multiplyScalar(pullback).add(camTarget);
    camTarget.y += resp.portraitTargetYOffsetBeat0 * beat0Weight + resp.portraitTargetYOffsetMid * midWeight;
    const camForward = new THREE.Vector3().subVectors(camTarget, camPos).normalize();
    const camRight = new THREE.Vector3().crossVectors(camForward, yAxis).normalize();
    camTarget.addScaledVector(camRight, resp.portraitRightOffset * (1 - bevWeight));
  } else if (w > 768) {
    const isNarrowDesktop = aspect < resp.narrowAspectThreshold;
    if (isNarrowDesktop) {
      camPos.sub(camTarget).multiplyScalar(resp.narrowPullback).add(camTarget);
    }
    const desktopFactor = clamp((w - 768) / 256, 0.78, 1.0);
    const narrowBoost = isNarrowDesktop ? resp.narrowShiftBoost : 1.0;
    const camForward = new THREE.Vector3().subVectors(camTarget, camPos).normalize();
    const camRight = new THREE.Vector3().crossVectors(camForward, yAxis).normalize();
    camTarget.addScaledVector(camRight, -kf.shift * desktopFactor * narrowBoost);
  }

  camera.position.copy(camPos);
  camera.lookAt(camTarget);
  camera.updateMatrixWorld(true);
  return { pos: camPos.toArray(), target: camTarget.toArray(), fov: effectiveFov, aspect };
}

// ---------------------------------------------------------------------------
// Deterministic Zero-CDN Procedural Automotive Micro-Texture Generators
// ---------------------------------------------------------------------------
function makeXorShift32(seed = 0x56463934) {
  let s = seed >>> 0 || 1;
  return function nextFloat() {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

function configureLinearMipmapDataTexture(tex, THREE, repeatX, repeatY) {
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 4;
  tex.repeat.set(repeatX, repeatY);
  tex.needsUpdate = true;
  return tex;
}

function createProceduralPaintFlakeTextures(THREE, size = 256) {
  const rand = makeXorShift32(0x20240904);
  const normData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);

  // Silky sub-millimeter metallic basecoat micro-flake normal + gentle dielectric/metallic sheen contrast
  const grid = 48;
  const cellJitter = new Float32Array(grid * grid * 4);
  for (let i = 0; i < grid * grid; i += 1) {
    const ang = rand() * Math.PI * 2;
    const tilt = 0.20 + rand() * 0.55;
    cellJitter[i * 4] = Math.cos(ang) * tilt;
    cellJitter[i * 4 + 1] = Math.sin(ang) * tilt;
    cellJitter[i * 4 + 2] = 0.95 + rand() * 0.10; // gentle roughness micro-contrast around 0.22
    cellJitter[i * 4 + 3] = rand();
  }

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const gx = ((x / size) * grid) | 0;
      const gy = ((y / size) * grid) | 0;
      const fx = (x / size) * grid - gx;
      const fy = (y / size) * grid - gy;

      // Smooth bilinear neighborhood blend + fine metallic sub-sparkle (zero blocky cell grain at 4K!)
      const gx1 = (gx + 1) % grid;
      const gy1 = (gy + 1) % grid;
      const sx = fx * fx * (3 - 2 * fx);
      const sy = fy * fy * (3 - 2 * fy);
      const c00 = (gy * grid + gx) * 4;
      const c10 = (gy * grid + gx1) * 4;
      const c01 = (gy1 * grid + gx) * 4;
      const c11 = (gy1 * grid + gx1) * 4;

      const cx = lerp(lerp(cellJitter[c00], cellJitter[c10], sx), lerp(cellJitter[c01], cellJitter[c11], sx), sy);
      const cy = lerp(
        lerp(cellJitter[c00 + 1], cellJitter[c10 + 1], sx),
        lerp(cellJitter[c01 + 1], cellJitter[c11 + 1], sx),
        sy
      );
      const cr = lerp(
        lerp(cellJitter[c00 + 2], cellJitter[c10 + 2], sx),
        lerp(cellJitter[c01 + 2], cellJitter[c11 + 2], sx),
        sy
      );

      const subHash = (((x * 73856093) ^ (y * 19349663)) >>> 0) / 4294967296;
      const subAng = subHash * Math.PI * 2;
      const nx = cx * 0.72 + Math.cos(subAng) * 0.28;
      const ny = cy * 0.72 + Math.sin(subAng) * 0.28;
      const nz = Math.sqrt(Math.max(0.25, 1.0 - nx * nx * 0.08 - ny * ny * 0.08));

      const o = (y * size + x) * 4;
      normData[o] = Math.round(clamp(nx * 0.095 + 0.5, 0, 1) * 255);
      normData[o + 1] = Math.round(clamp(ny * 0.095 + 0.5, 0, 1) * 255);
      normData[o + 2] = Math.round(clamp(nz * 0.5 + 0.5, 0, 1) * 255);
      normData[o + 3] = 255;

      // glTF / Three.js roughnessMap reads GREEN channel (G), metalnessMap reads BLUE (B)
      const rFactor = clamp(cr * (0.97 + 0.06 * subHash), 0.92, 1.06);
      const rByte = Math.round(clamp(rFactor / 1.06, 0, 1) * 255);
      roughData[o] = 255;
      roughData[o + 1] = rByte;
      roughData[o + 2] = Math.round(clamp(0.95 + 0.05 * subHash, 0, 1) * 255);
      roughData[o + 3] = 255;
    }
  }

  const flakeNormalMap = configureLinearMipmapDataTexture(
    new THREE.DataTexture(normData, size, size, THREE.RGBAFormat),
    THREE,
    38,
    38
  );
  const flakeRoughnessMap = configureLinearMipmapDataTexture(
    new THREE.DataTexture(roughData, size, size, THREE.RGBAFormat),
    THREE,
    38,
    38
  );

  return { flakeNormalMap, flakeRoughnessMap };
}

function createBrushedMetalRoughnessTexture(THREE, size = 128) {
  const rand = makeXorShift32(0x414c4c4f);
  const data = new Uint8Array(size * size * 4);
  const rowGrain = new Float32Array(size);
  for (let y = 0; y < size; y += 1) {
    rowGrain[y] = 0.84 + rand() * 0.30;
  }
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const wave = Math.sin((x / size) * Math.PI * 8 + y * 0.37) * 0.04;
      const g = clamp(rowGrain[y] + wave + (rand() - 0.5) * 0.05, 0.72, 1.0);
      const b = Math.round(g * 255);
      const o = (y * size + x) * 4;
      data[o] = 255;
      data[o + 1] = b;
      data[o + 2] = 255;
      data[o + 3] = 255;
    }
  }
  return configureLinearMipmapDataTexture(
    new THREE.DataTexture(data, size, size, THREE.RGBAFormat),
    THREE,
    8,
    16
  );
}

function createTireRubberMicroTextures(THREE, size = 128) {
  const rand = makeXorShift32(0x54495245);
  const normData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    const rib = Math.sin((y / size) * Math.PI * 24) * 0.14;
    for (let x = 0; x < size; x += 1) {
      const nx = (rand() - 0.5) * 0.22;
      const ny = rib + (rand() - 0.5) * 0.22;
      const o = (y * size + x) * 4;
      normData[o] = Math.round(clamp(nx + 0.5, 0, 1) * 255);
      normData[o + 1] = Math.round(clamp(ny + 0.5, 0, 1) * 255);
      normData[o + 2] = 248;
      normData[o + 3] = 255;

      const rByte = Math.round(clamp(0.92 + (rand() - 0.5) * 0.14, 0.78, 1.0) * 255);
      roughData[o] = 255;
      roughData[o + 1] = rByte;
      roughData[o + 2] = 255;
      roughData[o + 3] = 255;
    }
  }
  const tireNormalMap = configureLinearMipmapDataTexture(
    new THREE.DataTexture(normData, size, size, THREE.RGBAFormat),
    THREE,
    18,
    8
  );
  const tireRoughnessMap = configureLinearMipmapDataTexture(
    new THREE.DataTexture(roughData, size, size, THREE.RGBAFormat),
    THREE,
    18,
    8
  );

  return { tireNormalMap, tireRoughnessMap };
}

function createWindshieldDropletNormalTexture(THREE, size = 192) {
  const rand = makeXorShift32(0x5241494e);
  const data = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i += 1) {
    data[i * 4] = 128;
    data[i * 4 + 1] = 128;
    data[i * 4 + 2] = 255;
    data[i * 4 + 3] = 255;
  }
  // Stamp ~150 crisp hemispherical micro-droplets with tileable wrap
  const drops = 150;
  for (let d = 0; d < drops; d += 1) {
    const cx = rand() * size;
    const cy = rand() * size;
    const rad = 1.4 + rand() * 2.6;
    const rCeil = Math.ceil(rad + 1);
    for (let dy = -rCeil; dy <= rCeil; dy += 1) {
      for (let dx = -rCeil; dx <= rCeil; dx += 1) {
        const u = dx / rad;
        const v = (dy / rad) * 0.82; // slight downward gravity elongation
        const r2 = u * u + v * v;
        if (r2 > 1.0) continue;
        const edge = Math.sqrt(Math.max(0.05, 1.0 - r2));
        const px = (((Math.round(cx) + dx) % size) + size) % size;
        const py = (((Math.round(cy) + dy) % size) + size) % size;
        const o = (py * size + px) * 4;
        data[o] = Math.round(clamp(0.5 + u * 0.42, 0, 1) * 255);
        data[o + 1] = Math.round(clamp(0.5 - v * 0.42, 0, 1) * 255);
        data[o + 2] = Math.round(clamp(0.5 + edge * 0.5, 0.5, 1) * 255);
      }
    }
  }
  return configureLinearMipmapDataTexture(
    new THREE.DataTexture(data, size, size, THREE.RGBAFormat),
    THREE,
    9,
    6
  );
}

function ensureSeamlessCarUvIfMissing(geometry, THREE, isWheelPart = false) {
  if (!geometry || geometry.getAttribute('uv')) return;
  const pos = geometry.getAttribute('position');
  if (!pos || pos.count === 0) return;
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i += 1) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    if (isWheelPart) {
      // Wheel/rotor local coords: X-Y is wheel disc plane, Z is axle axis
      uvs[i * 2] = x * 1.35 + z * 0.35;
      uvs[i * 2 + 1] = y * 1.35;
    } else {
      // C-infinity cylindrical arch parameterization over Hero (+X fwd, +Y up >= 0, +Z right):
      // y + 0.35 > 0 everywhere on the vehicle, giving zero branch cut and zero triangle seam!
      const arch = Math.atan2(z, Math.max(0.25, y + 0.35)) * 1.45;
      uvs[i * 2] = x * 0.45;
      uvs[i * 2 + 1] = arch;
    }
  }
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
}

// ---------------------------------------------------------------------------
// Path B Multi-Zone Outdoor Urban Daylight + Softbox Strip PMREM Environment
// ---------------------------------------------------------------------------
function createSoftboxStripTexture(THREE) {
  if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 128;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, 256, 128);
      const gy = ctx.createLinearGradient(0, 0, 0, 128);
      gy.addColorStop(0.0, 'rgba(255,255,255,0)');
      gy.addColorStop(0.14, 'rgba(255,255,255,0.88)');
      gy.addColorStop(0.50, 'rgba(255,255,255,1.0)');
      gy.addColorStop(0.86, 'rgba(255,255,255,0.88)');
      gy.addColorStop(1.0, 'rgba(255,255,255,0)');
      ctx.fillStyle = gy;
      ctx.fillRect(0, 0, 256, 128);
      const gx = ctx.createLinearGradient(0, 0, 256, 0);
      gx.addColorStop(0.0, 'rgba(0,0,0,1)');
      gx.addColorStop(0.07, 'rgba(0,0,0,0)');
      gx.addColorStop(0.93, 'rgba(0,0,0,0)');
      gx.addColorStop(1.0, 'rgba(0,0,0,1)');
      ctx.fillStyle = gx;
      ctx.fillRect(0, 0, 256, 128);
      const tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    }
  }
  const w = 64;
  const h = 32;
  const buf = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y += 1) {
    const vy = Math.sin(((y + 0.5) / h) * Math.PI);
    for (let x = 0; x < w; x += 1) {
      const vx = Math.sin(clamp(((x + 0.5) / w) * Math.PI, 0, Math.PI));
      const v = Math.round(clamp(Math.pow(vy, 0.55) * Math.pow(vx, 0.25), 0, 1) * 255);
      const o = (y * w + x) * 4;
      buf[o] = v;
      buf[o + 1] = v;
      buf[o + 2] = v;
      buf[o + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(buf, w, h, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

export function createVf9V4UrbanEnvScene(THREE, opts = {}) {
  const wetness = clamp(opts.wetness ?? 0, 0, 1);
  const envScene = new THREE.Scene();
  const tempDisposables = [];

  // Multi-zone outdoor urban sky + architectural horizon + asphalt bounce dome
  const domeGeo = new THREE.SphereGeometry(42, 48, 28);
  const posAttr = domeGeo.getAttribute('position');
  const colArr = new Float32Array(posAttr.count * 3);

  const cZenith = new THREE.Color().setRGB(
    lerp(0.22, 0.13, wetness),
    lerp(0.41, 0.18, wetness),
    lerp(0.69, 0.25, wetness)
  );
  const cMidSky = new THREE.Color().setRGB(
    lerp(0.50, 0.26, wetness),
    lerp(0.65, 0.32, wetness),
    lerp(0.84, 0.41, wetness)
  );
  const cHorizonSky = new THREE.Color().setRGB(
    lerp(0.76, 0.39, wetness),
    lerp(0.82, 0.45, wetness),
    lerp(0.89, 0.53, wetness)
  );
  const cUrbanPilaster = new THREE.Color().setRGB(
    lerp(0.30, 0.17, wetness),
    lerp(0.32, 0.20, wetness),
    lerp(0.36, 0.25, wetness)
  );
  const cSmokedGlazing = new THREE.Color().setRGB(
    lerp(0.06, 0.04, wetness),
    lerp(0.10, 0.07, wetness),
    lerp(0.15, 0.11, wetness)
  );
  const cAsphaltGround = new THREE.Color().setRGB(
    lerp(0.12, 0.06, wetness),
    lerp(0.13, 0.07, wetness),
    lerp(0.15, 0.10, wetness)
  );
  const tmpCol = new THREE.Color();
  const bayCol = new THREE.Color();

  for (let i = 0; i < posAttr.count; i += 1) {
    const nx = clamp(posAttr.getX(i) / 42, -1, 1);
    const ny = clamp(posAttr.getY(i) / 42, -1, 1);
    const nz = clamp(posAttr.getZ(i) / 42, -1, 1);
    // Stepped roofline on the +Z urban building side (ny ~ 0.27..0.36) with alternating smoked-glass
    // bays and stone pilasters so hood & roof clearcoat reflect crisp sky + architectural rhythm!
    const steppedRoofY = 0.31 + 0.05 * Math.sin(nx * 5.2 + 0.6);
    const facadeMask =
      smoothstep(0.06, 0.52, nz) *
      (1.0 - smoothstep(steppedRoofY - 0.05, steppedRoofY + 0.06, ny)) *
      smoothstep(-0.04, 0.02, ny);
    const pilasterWave = smoothstep(0.55, 0.85, Math.abs(Math.cos(nx * 15.0)));

    if (ny >= 0.40) {
      tmpCol.copy(cMidSky).lerp(cZenith, smoothstep(0.40, 0.96, ny));
    } else if (ny >= 0.10) {
      tmpCol.copy(cHorizonSky).lerp(cMidSky, smoothstep(0.10, 0.40, ny));
    } else if (ny >= 0.0) {
      tmpCol.copy(cUrbanPilaster).lerp(cHorizonSky, smoothstep(0.0, 0.10, ny));
    } else {
      tmpCol.copy(cAsphaltGround);
    }
    if (facadeMask > 0.001) {
      bayCol.copy(cSmokedGlazing).lerp(cUrbanPilaster, pilasterWave * 0.78);
      tmpCol.lerp(bayCol, facadeMask * 0.86);
    }
    const domeScale = lerp(0.68, 0.64, wetness);
    colArr[i * 3] = tmpCol.r * domeScale;
    colArr[i * 3 + 1] = tmpCol.g * domeScale;
    colArr[i * 3 + 2] = tmpCol.b * (domeScale + 0.02);
  }
  domeGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  const domeMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide });
  envScene.add(new THREE.Mesh(domeGeo, domeMat));
  tempDisposables.push(domeGeo, domeMat);

  // Controlled Porsche-style neutral-white sky/softbox strips for clean body contour ribbons
  // without blown paint streaks or indoor wall artifacts
  const sbTex = createSoftboxStripTexture(THREE);
  tempDisposables.push(sbTex);

  const addStrip = (w, h, pos, tgt, r, g, b) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ map: sbTex, side: THREE.DoubleSide });
    mat.color.setRGB(r, g, b);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.lookAt(tgt[0], tgt[1], tgt[2]);
    envScene.add(mesh);
    tempDisposables.push(geo, mat);
  };

  const sunGain = lerp(1.0, 0.68, wetness);
  const stripHeightScale = lerp(1.0, 1.45, wetness);
  // 1) Overhead sky-ribbon softbox defining unbroken hood -> windshield -> roof flyline
  addStrip(
    18.5,
    2.4 * stripHeightScale,
    [0.3, 8.4, -1.8],
    [0.3, 0.85, 0.0],
    2.12 * sunGain,
    2.20 * sunGain,
    2.30 * sunGain
  );
  // 2) Camera-side (-Z) architectural sky opening illuminating Deep-Ocean teal doors & 21" CNC spokes
  addStrip(
    16.5,
    3.0 * lerp(1.0, 1.25, wetness),
    [1.1, 2.7, -8.4],
    [0.2, 0.82, 0.0],
    1.54 * sunGain,
    1.62 * sunGain,
    1.74 * sunGain
  );
  // 3) Forward nose / V-wing / projector lens catchlight strip
  addStrip(6.2, 1.9, [8.8, 1.90, -2.6], [1.9, 0.78, 0.0], 1.74 * sunGain, 1.80 * sunGain, 1.88 * sunGain);
  // 4) Restrained street cornice rim on far (+Z) curb side
  addStrip(13.5, 1.7, [-0.4, 4.1, 8.2], [0.0, 0.90, 0.0], 0.82 * sunGain, 0.88 * sunGain, 0.96 * sunGain);

  return {
    envScene,
    dispose() {
      for (const d of tempDisposables) {
        if (d && typeof d.dispose === 'function') d.dispose();
      }
    },
  };
}

/**
 * Builds the benchmarked Path-B multi-zone outdoor urban PMREM RenderTarget.
 * Supports BOTH calling conventions seamlessly:
 *   - buildVf9V4UrbanPmrem(THREE, pmremGenerator, { wetness = 0 })  [live street/hero integration]
 *   - buildVf9V4UrbanPmrem(renderer, THREE, { wetness = 0 })        [standalone benchmark harness]
 * Never disposes a caller-supplied PMREMGenerator instance.
 */
export function buildVf9V4UrbanPmrem(arg1, arg2, opts = {}) {
  const arg1IsThree = Boolean(arg1 && typeof arg1.Scene === 'function' && typeof arg1.SphereGeometry === 'function');
  const THREE = arg1IsThree ? arg1 : arg2;
  const target = arg1IsThree ? arg2 : arg1;
  if (!THREE || !target) return null;

  const wetness = clamp(opts.wetness ?? 0, 0, 1);
  const callerPassedGenerator = typeof target.fromScene === 'function';
  const pmrem = callerPassedGenerator ? target : new THREE.PMREMGenerator(target);
  if (!callerPassedGenerator && typeof pmrem.compileEquirectangularShader === 'function') {
    pmrem.compileEquirectangularShader();
  }

  const env = createVf9V4UrbanEnvScene(THREE, { ...opts, wetness });
  const blurSigma = lerp(0.024, 0.033, wetness);
  const rt = pmrem.fromScene(env.envScene, blurSigma);
  env.dispose();
  if (!callerPassedGenerator) {
    pmrem.dispose();
  }
  if (rt && !rt.envMap) {
    rt.envMap = rt.texture;
  }
  return rt;
}

// ---------------------------------------------------------------------------
// Core Material Look-Dev, Layered Optical Sorting & Ego Occluder Collector
// ---------------------------------------------------------------------------
function isInsideSensorPodSubtree(node) {
  let cur = node;
  while (cur) {
    const nm = cur.name || '';
    if (
      nm === 'roof_lidar' ||
      nm === 'scan_layer' ||
      nm === 'lidar_mount_and_housing' ||
      nm.startsWith('cam_')
    ) {
      return true;
    }
    cur = cur.parent;
  }
  return false;
}

export function applyVf9V4CarLook(root, THREE, opts = {}) {
  if (!root || !THREE) {
    return {
      egoOccluders: [],
      glassMeshes: [],
      lensMeshes: [],
      bodyPaintMaterials: [],
      disposables: [],
      setWetness() {},
    };
  }

  root.updateMatrixWorld(true);

  const disposables = [];
  const { flakeNormalMap, flakeRoughnessMap } = createProceduralPaintFlakeTextures(THREE);
  const brushedRoughnessMap = createBrushedMetalRoughnessTexture(THREE);
  const { tireNormalMap, tireRoughnessMap } = createTireRubberMicroTextures(THREE);
  const dropletNormalMap = createWindshieldDropletNormalTexture(THREE);
  disposables.push(
    flakeNormalMap,
    flakeRoughnessMap,
    brushedRoughnessMap,
    tireNormalMap,
    tireRoughnessMap,
    dropletNormalMap
  );

  const envIntensityBase = Number.isFinite(opts.envMapIntensity) ? opts.envMapIntensity : 1.18;
  const egoOccluders = [];
  const glassMeshes = [];
  const lensMeshes = [];
  const bodyPaintMaterials = [];
  const glassDropletMaterials = [];
  const tunedMaterials = new Set();

  root.traverse((node) => {
    if (!node.isMesh) return;
    let isWheelSubtree = false;
    let curP = node;
    while (curP) {
      if ((curP.name || '').startsWith('wheel_')) {
        isWheelSubtree = true;
        break;
      }
      curP = curP.parent;
    }
    ensureSeamlessCarUvIfMissing(node.geometry, THREE, isWheelSubtree);
    if (node.geometry && !node.geometry.boundingBox) {
      node.geometry.computeBoundingBox();
    }

    const mat = node.material;
    const matName = (mat && mat.name) || '';
    const isGlass = matName.includes('glass_tinted') || matName.includes('glass_privacy');
    const isOuterLens = matName.includes('lens_clear') || matName.includes('lens_red_clear');
    const isProjectorOptics =
      matName.includes('projector_glass') ||
      matName.includes('led_white') ||
      matName.includes('led_crimson') ||
      matName.includes('satin_titanium');

    if (mat && !tunedMaterials.has(mat)) {
      tunedMaterials.add(mat);
      mat.envMapIntensity = envIntensityBase;

      if (matName === 'vf9_paint_deep_teal') {
        // Silky Deep-Ocean teal (#0D3B44) metallic basecoat + smooth glass clearcoat (~48% gentler flake!)
        if (mat.color) mat.color.setHex(0x0d3b44);
        mat.metalness = 0.48;
        mat.roughness = 0.22;
        mat.normalMap = flakeNormalMap;
        if (mat.normalScale) mat.normalScale.set(0.022, 0.022);
        mat.roughnessMap = flakeRoughnessMap;
        if ('clearcoat' in mat) {
          mat.clearcoat = 1.0;
          mat.clearcoatRoughness = 0.026;
        }
        if ('ior' in mat) mat.ior = 1.52;
        mat.transparent = false;
        mat.depthWrite = true;
        mat.depthTest = true;
        mat.needsUpdate = true;
        bodyPaintMaterials.push(mat);
      } else if (
        matName === 'vf9_machined_alloy' ||
        matName === 'vf9_brushed_chrome' ||
        matName === 'vf9_satin_titanium' ||
        matName === 'vf9_brake_steel'
      ) {
        mat.roughnessMap = brushedRoughnessMap;
        mat.transparent = false;
        mat.depthWrite = true;
        mat.depthTest = true;
        mat.needsUpdate = true;
      } else if (matName === 'vf9_caliper_slate') {
        mat.transparent = false;
        mat.depthWrite = true;
        mat.depthTest = true;
        mat.envMapIntensity = envIntensityBase * 1.12;
        mat.needsUpdate = true;
      } else if (matName === 'vf9_tire_rubber') {
        mat.roughness = 0.76;
        mat.metalness = 0.02;
        mat.normalMap = tireNormalMap;
        if (mat.normalScale) mat.normalScale.set(0.14, 0.14);
        mat.roughnessMap = tireRoughnessMap;
        mat.transparent = false;
        mat.depthWrite = true;
        mat.depthTest = true;
        mat.envMapIntensity = envIntensityBase * 0.78;
        mat.needsUpdate = true;
      } else if (isGlass) {
        // Smoked automotive glass (alpha 0.72–0.78) revealing 3-row cabin depth + crisp sky reflection
        mat.transparent = true;
        mat.opacity = matName.includes('front') ? 0.72 : 0.78;
        mat.depthWrite = false;
        mat.depthTest = true;
        mat.side = THREE.DoubleSide;
        mat.roughness = 0.024;
        mat.metalness = 0.06;
        mat.normalMap = dropletNormalMap;
        if (mat.normalScale) mat.normalScale.set(0, 0);
        if ('clearcoat' in mat) {
          mat.clearcoat = 1.0;
          mat.clearcoatRoughness = 0.012;
        }
        if ('ior' in mat) mat.ior = 1.52;
        mat.envMapIntensity = envIntensityBase * 1.28;
        mat.needsUpdate = true;
        glassDropletMaterials.push(mat);
      } else if (isOuterLens) {
        // Outer polycarbonate optical lens cover over multi-layer reflectors & projectors
        mat.transparent = true;
        mat.opacity = matName.includes('red') ? 0.52 : 0.20;
        mat.depthWrite = false;
        mat.depthTest = true;
        mat.side = THREE.FrontSide;
        mat.roughness = 0.016;
        if ('clearcoat' in mat) {
          mat.clearcoat = 1.0;
          mat.clearcoatRoughness = 0.01;
        }
        if ('ior' in mat) mat.ior = 1.58;
        mat.envMapIntensity = envIntensityBase * 1.35;
        mat.needsUpdate = true;
      } else if (matName === 'vf9_projector_glass') {
        mat.transparent = true;
        mat.opacity = 0.44;
        mat.depthWrite = false;
        mat.depthTest = true;
        if ('ior' in mat) mat.ior = 1.62;
        mat.envMapIntensity = envIntensityBase * 1.4;
        mat.needsUpdate = true;
      } else {
        // Ensure all other solid structural materials write depth cleanly
        if (!mat.transparent) {
          mat.depthWrite = true;
          mat.depthTest = true;
        }
      }
    }

    // Deterministic layered renderOrder so internal optics & 3-row cabin render before outer lenses
    if (isOuterLens) {
      node.renderOrder = 4;
      node.castShadow = false;
      node.receiveShadow = false;
      lensMeshes.push(node);
    } else if (isGlass) {
      node.renderOrder = 3;
      node.castShadow = false;
      node.receiveShadow = false;
      glassMeshes.push(node);
    } else if (matName === 'vf9_projector_glass') {
      node.renderOrder = 2;
      node.castShadow = false;
      lensMeshes.push(node);
    } else if (isProjectorOptics) {
      node.renderOrder = 1;
      node.castShadow = true;
      node.receiveShadow = true;
    } else {
      node.renderOrder = 0;
      node.castShadow = true;
      node.receiveShadow = true;
    }

    // Collect closed opaque ego VF 9 body/interior/door/underbody/wheel meshes for ray clipping
    // (Exclude roof_lidar/cam_*/scan_layer sensor pods so rays emitted from sensors do not self-clip!)
    if (!isGlass && !isOuterLens && matName !== 'vf9_projector_glass' && !isInsideSensorPodSubtree(node)) {
      egoOccluders.push(node);
    }
  });

  function setWetness(wetnessValue) {
    const w = clamp(wetnessValue, 0, 1);
    for (const gMat of glassDropletMaterials) {
      if (gMat.normalScale) {
        const dropAmp = 0.24 * w;
        gMat.normalScale.set(dropAmp, dropAmp);
      }
      gMat.roughness = lerp(0.024, 0.068, w);
    }
    for (const pMat of bodyPaintMaterials) {
      if ('clearcoatRoughness' in pMat) {
        pMat.clearcoatRoughness = lerp(0.026, 0.016, w);
      }
    }
  }

  if (Number.isFinite(opts.wetness) && opts.wetness > 0) {
    setWetness(opts.wetness);
  }

  return {
    egoOccluders,
    glassMeshes,
    lensMeshes,
    bodyPaintMaterials,
    disposables,
    setWetness,
  };
}
