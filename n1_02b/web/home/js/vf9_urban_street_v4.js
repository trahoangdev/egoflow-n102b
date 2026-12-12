/**
 * N1-02B VF 9 Urban Street & Scroll-Driven Weather Module (V4)
 *
 * Builds a grounded 3D urban avenue at groundY = 0.0 under the VF 9 tires:
 * - Multi-lane asphalt roadway using CC0 ambientCG Asphalt012 (color, normal, roughness)
 *   with tire-track wear, separated thermoplastic lane markings, crosswalk & stop bar
 * - Raised bevelled concrete curbs (0.145 m) with expansion joints & storm-drain grates
 * - Jointed concrete sidewalk slabs with pavement contact AO strips
 * - Multi-bay 3D building facades with recessed shopfront doors, deep window reveals/sills,
 *   cornices, awnings, bollards, and streetlamp poles (exported as streetOccluders)
 * - Scroll-driven reversible Dry Daylight <-> Wet Rain weather across the 5 hero beats:
 *   - Beat 0 & Beat 1: clear sunlit daylight, dry matte asphalt, crisp shadows
 *   - Beat 2: overcast wet/rainy harder review case (puddle roughness 0.12-0.32,
 *     windshield droplet normal map, localized brief 3D rain streaks; settles to 0 idle RAF)
 *   - Beat 3 & 4: clean damp-to-clear transition for crisp BEV F0-F6 & story release
 */

function clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function smoothstep(edge0, edge1, x) {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Compute scroll-linked wetness factor in [0, 1].
 * - Beat 0 (0.00) & Beat 1 (0.28): 0.0 (clear sunlit daylight)
 * - Beat 2 (0.50): 1.0 (wet / rainy harder review case)
 * - Beat 3 (0.76) & Beat 4 (0.92+): smoothly dries back to 0.08 so BEV lines pop cleanly
 */
export function computeWeatherWetness(progress, weatherOverride = null) {
  if (weatherOverride === 'dry') return 0;
  if (weatherOverride === 'wet') return 1;
  const u = clamp01(progress);
  const rainIn = smoothstep(0.35, 0.46, u);
  const rainOut = 1 - smoothstep(0.58, 0.72, u);
  return clamp01(rainIn * rainOut);
}

function createProceduralAsphaltFallbackTextures(THREE) {
  const size = 256;
  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cctx = colorCanvas.getContext('2d');
  cctx.fillStyle = '#40444b';
  cctx.fillRect(0, 0, size, size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rctx = roughCanvas.getContext('2d');
  rctx.fillStyle = 'rgb(214,214,214)';
  rctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 4200; i += 1) {
    const x = ((i * 7919) % 251) * (size / 251);
    const y = ((i * 104729) % 253) * (size / 253);
    const tone = 48 + ((i * 37) % 44);
    cctx.fillStyle = `rgb(${tone},${tone + 2},${tone + 4})`;
    cctx.fillRect(x, y, 2, 2);
    const rTone = 185 + ((i * 29) % 58);
    rctx.fillStyle = `rgb(${rTone},${rTone},${rTone})`;
    rctx.fillRect(x, y, 2, 2);
  }

  const colorTex = new THREE.CanvasTexture(colorCanvas);
  colorTex.colorSpace = THREE.SRGBColorSpace;
  colorTex.wrapS = THREE.RepeatWrapping;
  colorTex.wrapT = THREE.RepeatWrapping;

  const roughTex = new THREE.CanvasTexture(roughCanvas);
  roughTex.wrapS = THREE.RepeatWrapping;
  roughTex.wrapT = THREE.RepeatWrapping;

  return { colorTex, roughTex };
}

function createPuddleAndWearMap(THREE) {
  const w = 512;
  const h = 256;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  // R = puddle weight [0..255], G = tire-track wear [0..255], B = micro grime
  ctx.fillStyle = 'rgb(0, 0, 128)';
  ctx.fillRect(0, 0, w, h);

  // Tire-track wear bands (map spans X in [-42, 42], Z in [-5.55, 7.55])
  const zToPy = (z) => ((z + 5.55) / 13.1) * h;
  const xToPx = (x) => ((x + 42) / 84) * w;

  const trackZs = [-4.45, -2.95, -0.82, 0.82, 2.92, 4.48, 6.25];
  for (const tz of trackZs) {
    const py = zToPy(tz);
    const g = ctx.createLinearGradient(0, py - 10, 0, py + 10);
    g.addColorStop(0, 'rgba(20, 0, 0, 0)');
    g.addColorStop(0.5, 'rgba(60, 195, 40, 0.85)');
    g.addColorStop(1, 'rgba(20, 0, 0, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, py - 10, w, 20);
  }

  // Deterministic realistic roadside & lane-depression puddles
  const puddles = [
    { x: -11.5, z: 4.9, rx: 4.4, rz: 1.1, alpha: 0.92 },
    { x: -5.2, z: -2.6, rx: 3.4, rz: 1.15, alpha: 0.88 },
    { x: -2.4, z: 2.8, rx: 3.8, rz: 1.25, alpha: 0.94 },
    { x: 1.8, z: -1.65, rx: 4.4, rz: 1.15, alpha: 0.95 },
    { x: 4.6, z: 6.15, rx: 4.8, rz: 1.15, alpha: 0.98 },
    { x: 6.2, z: 1.35, rx: 3.5, rz: 1.1, alpha: 0.90 },
    { x: 11.5, z: -3.2, rx: 4.2, rz: 1.25, alpha: 0.92 },
    { x: 15.8, z: 4.2, rx: 5.0, rz: 1.2, alpha: 0.92 },
    { x: -18.0, z: 2.1, rx: 4.6, rz: 1.1, alpha: 0.86 },
  ];
  for (const p of puddles) {
    const cx = xToPx(p.x);
    const cy = zToPy(p.z);
    const prx = (p.rx / 84) * w;
    const pry = (p.rz / 13.1) * h;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, pry / Math.max(1, prx));
    const grad = ctx.createRadialGradient(0, 0, prx * 0.12, 0, 0, prx);
    grad.addColorStop(0, `rgba(255, 80, 0, ${p.alpha})`);
    grad.addColorStop(0.58, `rgba(210, 60, 0, ${p.alpha * 0.78})`);
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, prx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

function createSidewalkSlabTexture(THREE) {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');

  ctx.fillStyle = '#a3a5a1';
  ctx.fillRect(0, 0, size, size);

  // Fine aggregate concrete speckle
  for (let i = 0; i < 4500; i += 1) {
    const x = ((i * 7919) % 509) * (size / 509);
    const y = ((i * 104729) % 503) * (size / 503);
    const v = 148 + ((i * 31) % 34);
    ctx.fillStyle = `rgb(${v},${v},${v - 2})`;
    ctx.fillRect(x, y, 1.5, 1.5);
  }

  // Expansion seams (2x2 slab grid per tile)
  ctx.strokeStyle = 'rgba(54, 58, 64, 0.55)';
  ctx.lineWidth = 3;
  for (const pos of [0, size * 0.5]) {
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, pos);
    ctx.lineTo(size, pos);
    ctx.stroke();
  }

  // Subtle chamfer highlight next to seams
  ctx.strokeStyle = 'rgba(220, 222, 218, 0.25)';
  ctx.lineWidth = 1.5;
  for (const pos of [3, size * 0.5 + 3]) {
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, size);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(21, 1.15);
  tex.anisotropy = 4;
  return tex;
}

function createFacadePlasterTexture(THREE, baseHex, seedOffset = 0) {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  // Architectural cut-stone / precast panel variation
  const cols = 4;
  const rows = 8;
  const cw = size / cols;
  const rh = size / rows;
  for (let r = 0; r < rows; r += 1) {
    for (let col = 0; col < cols; col += 1) {
      const shift = (r % 2) * (cw * 0.5);
      const x = (col * cw + shift) % size;
      const hash = ((r * 31 + col * 17 + seedOffset) % 13) - 6;
      ctx.fillStyle = hash > 0 ? `rgba(255,255,255,${(hash * 0.008).toFixed(3)})` : `rgba(0,0,0,${(-hash * 0.010).toFixed(3)})`;
      ctx.fillRect(x, r * rh, cw - 2, rh - 2);
      if (x + cw > size) {
        ctx.fillRect(0, r * rh, (x + cw) - size - 2, rh - 2);
      }
    }
  }

  // Fine stone aggregate micro-grain
  for (let i = 0; i < 4200; i += 1) {
    const x = (((i + seedOffset) * 7919) % 509) * (size / 509);
    const y = (((i + seedOffset) * 104729) % 503) * (size / 503);
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.032)' : 'rgba(0,0,0,0.048)';
    ctx.fillRect(x, y, 2, 2);
  }
  // Crisp horizontal & staggered vertical stone reveal joints
  ctx.fillStyle = 'rgba(12,16,22,0.16)';
  for (let r = 0; r < rows; r += 1) {
    ctx.fillRect(0, r * rh, size, 2);
    const shift = (r % 2) * (cw * 0.5);
    for (let col = 0; col < cols; col += 1) {
      const jx = (col * cw + shift) % size;
      ctx.fillRect(jx, r * rh, 2, rh);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2.2, 2.0);
  tex.anisotropy = 4;
  return tex;
}

function createArchitecturalGlazingTexture(THREE) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  // Deep architectural smoked curtain-wall gradient with subtle interior gallery depth
  const g = ctx.createLinearGradient(0, 0, 0, size);
  g.addColorStop(0.0, '#1e3042');
  g.addColorStop(0.38, '#13202e');
  g.addColorStop(0.74, '#0f1926');
  g.addColorStop(1.0, '#0b121c');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);

  // Subtle vertical reflection bands + recessed interior ceiling soffit hint
  ctx.fillStyle = 'rgba(180, 210, 238, 0.08)';
  ctx.fillRect(18, 0, 34, size);
  ctx.fillRect(142, 0, 26, size);
  ctx.fillStyle = 'rgba(255, 224, 178, 0.09)';
  ctx.fillRect(12, 28, size - 24, 18);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRainDropletNormalTexture(THREE) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  // Neutral tangent normal (128, 128, 255)
  ctx.fillStyle = 'rgb(128, 128, 255)';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 185; i += 1) {
    const cx = (((i * 4999 + 17) % 247) + 4) * (size / 256);
    const cy = (((i * 8191 + 53) % 247) + 4) * (size / 256);
    const r = 1.6 + (i % 5) * 0.72;
    const g = ctx.createRadialGradient(cx - r * 0.25, cy - r * 0.25, r * 0.1, cx, cy, r);
    g.addColorStop(0.0, 'rgb(165, 165, 255)');
    g.addColorStop(0.55, 'rgb(92, 165, 240)');
    g.addColorStop(0.88, 'rgb(185, 88, 215)');
    g.addColorStop(1.0, 'rgba(128, 128, 255, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 3);
  return tex;
}

function createOutdoorSoftboxStripTexture(THREE) {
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
  gradY.addColorStop(0.18, 'rgba(255,255,255,0.85)');
  gradY.addColorStop(0.5, 'rgba(255,255,255,1.0)');
  gradY.addColorStop(0.82, 'rgba(255,255,255,0.85)');
  gradY.addColorStop(1.0, 'rgba(255,255,255,0)');
  ctx.fillStyle = gradY;
  ctx.fillRect(0, 0, w, h);

  const gradX = ctx.createLinearGradient(0, 0, w, 0);
  gradX.addColorStop(0.0, 'rgba(0,0,0,1)');
  gradX.addColorStop(0.1, 'rgba(0,0,0,0)');
  gradX.addColorStop(0.9, 'rgba(0,0,0,0)');
  gradX.addColorStop(1.0, 'rgba(0,0,0,1)');
  ctx.fillStyle = gradX;
  ctx.fillRect(0, 0, w, h);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildOutdoorEnvScene(THREE, isWet) {
  const envScene = new THREE.Scene();
  const tempDisposables = [];

  const domeGeo = new THREE.SphereGeometry(40, 36, 24);
  const posAttr = domeGeo.getAttribute('position');
  const colArr = new Float32Array(posAttr.count * 3);

  const cZenith = new THREE.Color(isWet ? 0x3b4757 : 0x5d8fc8);
  const cMidSky = new THREE.Color(isWet ? 0x5c6979 : 0x9fc2e6);
  const cHorizon = new THREE.Color(isWet ? 0x7e8a98 : 0xe4ecf4);
  const cGround = new THREE.Color(isWet ? 0x1b2028 : 0x2c3037);
  const tmp = new THREE.Color();

  for (let i = 0; i < posAttr.count; i += 1) {
    const ny = Math.max(-1, Math.min(1, posAttr.getY(i) / 40));
    if (ny >= 0.36) {
      tmp.copy(cMidSky).lerp(cZenith, smoothstep(0.36, 0.95, ny));
    } else if (ny >= 0.0) {
      tmp.copy(cHorizon).lerp(cMidSky, smoothstep(0.0, 0.36, ny));
    } else {
      tmp.copy(cGround).lerp(cHorizon, smoothstep(-0.14, 0.0, ny));
    }
    colArr[i * 3] = tmp.r;
    colArr[i * 3 + 1] = tmp.g;
    colArr[i * 3 + 2] = tmp.b;
  }
  domeGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  const domeMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide });
  envScene.add(new THREE.Mesh(domeGeo, domeMat));
  tempDisposables.push(domeGeo, domeMat);

  const stripTex = createOutdoorSoftboxStripTexture(THREE);
  tempDisposables.push(stripTex);

  const addReflector = (w, h, pos, target, r, g, b) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ map: stripTex, side: THREE.DoubleSide });
    mat.color.setRGB(r, g, b);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(pos[0], pos[1], pos[2]);
    m.lookAt(target[0], target[1], target[2]);
    envScene.add(m);
    tempDisposables.push(geo, mat);
  };

  if (!isWet) {
    // Crisp clear-daylight sky + architectural softbox ribbons (neutral-warm, zero magenta spill)
    addReflector(20.0, 3.6, [1.5, 8.8, -1.6], [0.4, 0.8, 0.0], 3.1, 3.12, 3.15);
    addReflector(14.0, 2.8, [6.2, 6.4, -3.5], [1.4, 0.9, 0.0], 2.9, 2.88, 2.82);
    addReflector(19.0, 3.4, [0.4, 2.5, -8.8], [0.2, 0.8, 0.0], 1.75, 1.84, 1.94);
    addReflector(16.0, 1.8, [0.2, 3.9, -6.2], [0.2, 0.9, 0.0], 2.35, 2.40, 2.44);
    addReflector(16.0, 2.4, [0.0, 3.8, 7.6], [0.0, 0.9, 0.0], 1.35, 1.40, 1.48);
  } else {
    // Diffused overcast rain-sky dome + soft broad horizon glow + cool wet-street bounce
    addReflector(24.0, 6.5, [0.5, 9.2, -1.0], [0.2, 0.8, 0.0], 2.05, 2.15, 2.26);
    addReflector(20.0, 4.4, [0.4, 2.8, -8.5], [0.2, 0.8, 0.0], 1.45, 1.54, 1.66);
    addReflector(18.0, 3.4, [0.0, 3.4, 8.0], [0.0, 0.9, 0.0], 1.32, 1.40, 1.52);
  }

  return {
    envScene,
    dispose() {
      for (const d of tempDisposables) {
        if (d && typeof d.dispose === 'function') d.dispose();
      }
    },
  };
}

function createSkyDome(THREE) {
  const skyGeo = new THREE.SphereGeometry(95, 36, 20);
  const posAttr = skyGeo.getAttribute('position');
  const uvArr = new Float32Array(posAttr.count * 2);
  for (let i = 0; i < posAttr.count; i += 1) {
    const ny = Math.max(-1, Math.min(1, posAttr.getY(i) / 95));
    uvArr[i * 2] = 0.5;
    uvArr[i * 2 + 1] = ny * 0.5 + 0.5;
  }
  skyGeo.setAttribute('uv', new THREE.BufferAttribute(uvArr, 2));

  const uniforms = {
    uWetness: { value: 0 },
  };
  const skyMat = new THREE.ShaderMaterial({
    uniforms,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    vertexShader: `
      varying float vNy;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vNy = clamp(normalize(wp.xyz).y, -1.0, 1.0);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform float uWetness;
      varying float vNy;
      void main() {
        vec3 dryZenith = vec3(0.24, 0.44, 0.72);
        vec3 dryMid    = vec3(0.45, 0.63, 0.82);
        vec3 dryHoriz  = vec3(0.66, 0.76, 0.86);
        vec3 dryGround = vec3(0.18, 0.20, 0.23);

        vec3 wetZenith = vec3(0.20, 0.25, 0.32);
        vec3 wetMid    = vec3(0.34, 0.40, 0.48);
        vec3 wetHoriz  = vec3(0.51, 0.56, 0.62);
        vec3 wetGround = vec3(0.10, 0.12, 0.15);

        vec3 z = mix(dryZenith, wetZenith, uWetness);
        vec3 m = mix(dryMid, wetMid, uWetness);
        vec3 h = mix(dryHoriz, wetHoriz, uWetness);
        vec3 g = mix(dryGround, wetGround, uWetness);

        vec3 col;
        if (vNy >= 0.32) {
          col = mix(m, z, smoothstep(0.32, 0.90, vNy));
        } else if (vNy >= 0.0) {
          col = mix(h, m, smoothstep(0.0, 0.32, vNy));
        } else {
          col = mix(g, h, smoothstep(-0.12, 0.0, vNy));
        }
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
  });
  const mesh = new THREE.Mesh(skyGeo, skyMat);
  mesh.renderOrder = -10;
  return { mesh, geo: skyGeo, mat: skyMat, uniforms };
}

/**
 * Create the complete N1-02B V4 3D Urban Street, lighting, PMREM weather environments,
 * and scroll-linked dry/wet weather controller.
 */
export function createUrbanStreetV4(
  THREE,
  { scene, renderer, pmremGenerator, externalDryEnvRT = null, externalWetEnvRT = null, basePath = './assets/street/' } = {}
) {
  const streetGroup = new THREE.Group();
  streetGroup.name = 'vf9_urban_street_v4';
  scene.add(streetGroup);

  const streetOccluders = [];
  const disposables = [];
  const vehicleGlassSnapshots = [];
  let streetReadyResolve = null;
  const texturesReadyPromise = new Promise((resolve) => {
    streetReadyResolve = resolve;
  });

  // 1. Sky Dome + Fog
  const sky = createSkyDome(THREE);
  scene.add(sky.mesh);
  disposables.push(sky.geo, sky.mat);

  const dryFogColor = new THREE.Color(0xd7e2ed);
  const wetFogColor = new THREE.Color(0x636f7d);
  const sceneFog = new THREE.FogExp2(dryFogColor.getHex(), 0.0075);
  scene.fog = sceneFog;

  // 2. Outdoor PMREM environments: prefer Path B structured PMREMs from vf9_car_look_v4.js when supplied
  let dryEnvRT = externalDryEnvRT;
  let wetEnvRT = externalWetEnvRT;
  let ownsEnvRT = false;
  if (!dryEnvRT && pmremGenerator) {
    ownsEnvRT = true;
    const dryEnv = buildOutdoorEnvScene(THREE, false);
    dryEnvRT = pmremGenerator.fromScene(dryEnv.envScene, 0.028);
    dryEnv.dispose();
    const wetEnv = buildOutdoorEnvScene(THREE, true);
    wetEnvRT = pmremGenerator.fromScene(wetEnv.envScene, 0.035);
    wetEnv.dispose();
  }
  if (dryEnvRT) {
    scene.environment = dryEnvRT.texture;
    scene.environmentIntensity = 1.12;
  }

  // 3. Daylight / Overcast Lighting Rig (balanced so Path B clearcoat + Deep-Ocean teal read crisply without hood washout)
  const sunKeyLight = new THREE.DirectionalLight(0xfff7e8, 1.85);
  sunKeyLight.position.set(9.5, 13.5, -10.5);
  sunKeyLight.castShadow = true;
  sunKeyLight.shadow.mapSize.set(2048, 2048);
  sunKeyLight.shadow.camera.near = 1.0;
  sunKeyLight.shadow.camera.far = 36.0;
  sunKeyLight.shadow.camera.left = -12.0;
  sunKeyLight.shadow.camera.right = 14.0;
  sunKeyLight.shadow.camera.top = 12.0;
  sunKeyLight.shadow.camera.bottom = -12.0;
  sunKeyLight.shadow.bias = -0.00035;
  sunKeyLight.shadow.normalBias = 0.015;
  scene.add(sunKeyLight);

  const skyBounceLight = new THREE.DirectionalLight(0xd9e8f8, 0.68);
  skyBounceLight.position.set(-4.5, 7.0, -9.5);
  scene.add(skyBounceLight);

  const flankFillLight = new THREE.DirectionalLight(0xeef5fc, 0.78);
  flankFillLight.position.set(5.2, 2.1, -8.5);
  scene.add(flankFillLight);

  const backRimLight = new THREE.DirectionalLight(0xf6efe6, 0.60);
  backRimLight.position.set(-7.5, 4.2, 8.0);
  scene.add(backRimLight);

  const hemiLight = new THREE.HemisphereLight(0xbcd7f4, 0x3f434a, 0.62);
  scene.add(hemiLight);

  // 4. Asphalt Roadway (CC0 ambientCG Asphalt012 + wet puddle & tire-wear shader modulation)
  const fallbackAsphalt = createProceduralAsphaltFallbackTextures(THREE);
  const puddleWearMap = createPuddleAndWearMap(THREE);
  disposables.push(fallbackAsphalt.colorTex, fallbackAsphalt.roughTex, puddleWearMap);

  const roadUniforms = {
    uWetness: { value: 0 },
    uPuddleWearMap: { value: puddleWearMap },
  };

  const roadMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: fallbackAsphalt.colorTex,
    roughnessMap: fallbackAsphalt.roughTex,
    roughness: 0.86,
    metalness: 0.04,
    normalScale: new THREE.Vector2(0.85, 0.85),
  });

  roadMat.onBeforeCompile = (shader) => {
    shader.uniforms.uWetness = roadUniforms.uWetness;
    shader.uniforms.uPuddleWearMap = roadUniforms.uPuddleWearMap;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         varying vec2 vStreetWorldXZ;`
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
         vec4 streetWp = modelMatrix * vec4(transformed, 1.0);
         vStreetWorldXZ = streetWp.xz;`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform float uWetness;
         uniform sampler2D uPuddleWearMap;
         varying vec2 vStreetWorldXZ;`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
         vec2 pwUv = vec2((vStreetWorldXZ.x + 42.0) / 84.0, (vStreetWorldXZ.y + 5.55) / 13.1);
         vec3 pwSample = texture2D(uPuddleWearMap, clamp(pwUv, 0.0, 1.0)).rgb;
         float puddleMask = pwSample.r;
         float trackWear = pwSample.g;
         // Subtle tire-track polishing / oil darkening in dry & wet
         diffuseColor.rgb *= mix(1.0, 0.86, trackWear * 0.65);
         // Wet porosity darkening + deeper puddle tone
         float wetDarken = mix(1.0, 0.56, uWetness) * mix(1.0, 0.78, puddleMask * uWetness);
         diffuseColor.rgb *= wetDarken;`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
         vec2 pwUvR = vec2((vStreetWorldXZ.x + 42.0) / 84.0, (vStreetWorldXZ.y + 5.55) / 13.1);
         vec3 pwSampleR = texture2D(uPuddleWearMap, clamp(pwUvR, 0.0, 1.0)).rgb;
         float puddleMaskR = pwSampleR.r;
         float trackWearR = pwSampleR.g;
         // Dry tire-track polish
         roughnessFactor *= mix(1.0, 0.90, trackWearR * 0.5);
         // Wet damp asphalt (0.42) + mirror-like shallow puddles (0.12 - 0.24)
         float dampTarget = mix(roughnessFactor, 0.42, uWetness * 0.78);
         float puddleTarget = mix(0.24, 0.12, puddleMaskR);
         roughnessFactor = mix(dampTarget, puddleTarget, clamp(puddleMaskR * uWetness * 1.15, 0.0, 1.0));`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
         vec2 pwUvN = vec2((vStreetWorldXZ.x + 42.0) / 84.0, (vStreetWorldXZ.y + 5.55) / 13.1);
         float puddleMaskN = texture2D(uPuddleWearMap, clamp(pwUvN, 0.0, 1.0)).r;
         // Flatten micro-aggregate normal inside standing water puddles
         normal = normalize(mix(normal, vNormal, clamp(puddleMaskN * uWetness * 0.90, 0.0, 0.92)));`
      );
  };
  disposables.push(roadMat);

  // Widened carriageway: Z in [-5.55, +7.55] (13.1 m wide) so Beat 3 BEV car-01 stays inside asphalt lanes clear of curbs/bollards
  const roadGeo = new THREE.PlaneGeometry(84, 13.1, 1, 1);
  const roadMesh = new THREE.Mesh(roadGeo, roadMat);
  roadMesh.name = 'street_asphalt_road';
  roadMesh.rotation.x = -Math.PI / 2;
  roadMesh.position.set(0, 0.0, 1.0);
  roadMesh.receiveShadow = true;
  streetGroup.add(roadMesh);
  disposables.push(roadGeo);

  // Load real CC0 ambientCG Asphalt012 textures asynchronously (clean swap + callback)
  const texLoader = new THREE.TextureLoader();
  let pendingLoads = 3;
  const finishLoadCheck = () => {
    pendingLoads -= 1;
    if (pendingLoads <= 0 && streetReadyResolve) {
      streetReadyResolve();
      streetReadyResolve = null;
    }
  };
  const configureRepeat = (tex, isSrgb = false) => {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(24, 3.75);
    tex.anisotropy = Math.min(8, renderer?.capabilities?.getMaxAnisotropy?.() || 4);
    if (isSrgb) tex.colorSpace = THREE.SRGBColorSpace;
    disposables.push(tex);
  };
  texLoader.load(
    `${basePath}asphalt012_color_1k.jpg`,
    (t) => {
      configureRepeat(t, true);
      roadMat.map = t;
      roadMat.needsUpdate = true;
      finishLoadCheck();
    },
    undefined,
    finishLoadCheck
  );
  texLoader.load(
    `${basePath}asphalt012_normal_gl_1k.jpg`,
    (t) => {
      configureRepeat(t, false);
      roadMat.normalMap = t;
      roadMat.needsUpdate = true;
      finishLoadCheck();
    },
    undefined,
    finishLoadCheck
  );
  texLoader.load(
    `${basePath}asphalt012_roughness_1k.jpg`,
    (t) => {
      configureRepeat(t, false);
      roadMat.roughnessMap = t;
      roadMat.needsUpdate = true;
      finishLoadCheck();
    },
    undefined,
    finishLoadCheck
  );

  // 5. Separated Thermoplastic Lane Paint, Crosswalk & Stop Bar (y = 0.003 m)
  const paintWhiteMat = new THREE.MeshStandardMaterial({
    color: 0xe6e8eb,
    roughness: 0.62,
    metalness: 0.02,
  });
  const paintAmberMat = new THREE.MeshStandardMaterial({
    color: 0xd9a441,
    roughness: 0.64,
    metalness: 0.02,
  });
  disposables.push(paintWhiteMat, paintAmberMat);

  const addRoadMarking = (x, z, lenX, widZ, mat) => {
    const g = new THREE.PlaneGeometry(lenX, widZ);
    const m = new THREE.Mesh(g, mat);
    m.rotation.x = -Math.PI / 2;
    m.position.set(x, 0.003, z);
    m.receiveShadow = true;
    streetGroup.add(m);
    disposables.push(g);
  };

  // Dashed divider between ego lane and +Z target lane (Z = +1.85), plus shoulder line at Z = +5.65
  for (let x = -38; x <= 38; x += 8.0) {
    if (x > 7.5 && x < 14.5) continue; // clear through crosswalk
    addRoadMarking(x, 1.85, 3.2, 0.14, paintWhiteMat);
  }
  // Double amber median divider at Z = -1.85 separating oncoming lane
  addRoadMarking(-16.5, -1.75, 49.0, 0.11, paintAmberMat);
  addRoadMarking(-16.5, -1.96, 49.0, 0.11, paintAmberMat);
  addRoadMarking(27.5, -1.75, 29.0, 0.11, paintAmberMat);
  addRoadMarking(27.5, -1.96, 29.0, 0.11, paintAmberMat);
  // Lane-outer edge lines (Z = +5.65 target lane outer boundary, Z = +7.18 & -5.18 gutter edges)
  addRoadMarking(0, 5.65, 84.0, 0.12, paintWhiteMat);
  addRoadMarking(0, 7.18, 84.0, 0.12, paintWhiteMat);
  addRoadMarking(0, -5.18, 84.0, 0.12, paintWhiteMat);
  // Stop bar + pedestrian crosswalk ahead of VF 9
  addRoadMarking(8.4, 1.65, 0.36, 7.2, paintWhiteMat);
  for (let cz = -4.6; cz <= 6.6; cz += 1.05) {
    addRoadMarking(11.1, cz, 3.0, 0.48, paintWhiteMat);
  }

  // 6. Raised Bevelled Concrete Curbs (h = 0.145 m) + Sidewalk Slabs + Storm-Drain Grates
  const slabTex = createSidewalkSlabTexture(THREE);
  const concreteMat = new THREE.MeshStandardMaterial({
    color: 0xc2c4be,
    map: slabTex,
    roughness: 0.88,
    metalness: 0.02,
  });
  const curbConcreteMat = new THREE.MeshStandardMaterial({
    color: 0xb0b2ac,
    roughness: 0.84,
    metalness: 0.03,
  });
  const curbJointMat = new THREE.MeshStandardMaterial({
    color: 0x52565c,
    roughness: 0.92,
    metalness: 0.05,
  });
  const drainIronMat = new THREE.MeshStandardMaterial({
    color: 0x2c3138,
    roughness: 0.56,
    metalness: 0.72,
  });
  disposables.push(slabTex, concreteMat, curbConcreteMat, curbJointMat, drainIronMat);

  // Extrude bevelled curb profile in YZ plane along X
  const buildCurbProfileGeo = (lengthX) => {
    const shape = new THREE.Shape();
    // Cross-section in (zLocal, yLocal): road-side bevelled step up from 0 to 0.145
    shape.moveTo(0, 0);
    shape.lineTo(0.28, 0);
    shape.lineTo(0.28, 0.145);
    shape.lineTo(0.055, 0.145);
    shape.lineTo(0.015, 0.105);
    shape.lineTo(0, 0.0);
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: lengthX,
      bevelEnabled: false,
      steps: 1,
    });
    // Rotate so extrusion depth (local +Z) lies along +X, shape X lies along +Z
    geo.rotateY(Math.PI / 2);
    geo.translate(-lengthX * 0.5, 0, 0);
    geo.computeVertexNormals();
    return geo;
  };

  const curbGeoFar = buildCurbProfileGeo(84);
  const curbFar = new THREE.Mesh(curbGeoFar, curbConcreteMat);
  curbFar.name = 'street_curb_far';
  curbFar.position.set(0, 0, 7.55);
  curbFar.castShadow = true;
  curbFar.receiveShadow = true;
  streetGroup.add(curbFar);
  streetOccluders.push(curbFar);
  disposables.push(curbGeoFar);

  const curbGeoNear = buildCurbProfileGeo(84);
  curbGeoNear.scale(1, 1, -1); // mirror inward bevel facing road
  curbGeoNear.computeVertexNormals();
  const curbNear = new THREE.Mesh(curbGeoNear, curbConcreteMat);
  curbNear.name = 'street_curb_near';
  curbNear.position.set(0, 0, -5.55);
  curbNear.castShadow = true;
  curbNear.receiveShadow = true;
  streetGroup.add(curbNear);
  streetOccluders.push(curbNear);
  disposables.push(curbGeoNear);

  // Curb expansion seam strips every 2.0 m (visible architectural segmentation)
  const seamGeo = new THREE.BoxGeometry(0.018, 0.147, 0.285);
  disposables.push(seamGeo);
  for (let sx = -32; sx <= 32; sx += 2.0) {
    const sf = new THREE.Mesh(seamGeo, curbJointMat);
    sf.position.set(sx, 0.074, 7.69);
    streetGroup.add(sf);
    const sn = new THREE.Mesh(seamGeo, curbJointMat);
    sn.position.set(sx, 0.074, -5.69);
    streetGroup.add(sn);
  }

  // Sidewalk slabs (far Z in [+7.83, +12.43], near Z in [-10.43, -5.83])
  const sidewalkGeo = new THREE.BoxGeometry(84, 0.145, 4.6);
  const sidewalkFar = new THREE.Mesh(sidewalkGeo, concreteMat);
  sidewalkFar.name = 'street_sidewalk_far';
  sidewalkFar.position.set(0, 0.0725, 10.13);
  sidewalkFar.receiveShadow = true;
  streetGroup.add(sidewalkFar);
  streetOccluders.push(sidewalkFar);

  const sidewalkNear = new THREE.Mesh(sidewalkGeo, concreteMat);
  sidewalkNear.name = 'street_sidewalk_near';
  sidewalkNear.position.set(0, 0.0725, -8.13);
  sidewalkNear.receiveShadow = true;
  streetGroup.add(sidewalkNear);
  streetOccluders.push(sidewalkNear);
  disposables.push(sidewalkGeo);

  // Storm-drain grates in curb gutter
  const grateFrameGeo = new THREE.BoxGeometry(0.95, 0.012, 0.34);
  const grateSlotGeo = new THREE.BoxGeometry(0.04, 0.016, 0.24);
  disposables.push(grateFrameGeo, grateSlotGeo);
  for (const gx of [-10.0, 3.8, 17.5]) {
    for (const gz of [7.36, -5.36]) {
      const gf = new THREE.Mesh(grateFrameGeo, drainIronMat);
      gf.position.set(gx, 0.005, gz);
      streetGroup.add(gf);
      for (let s = -3; s <= 3; s += 1) {
        const slot = new THREE.Mesh(grateSlotGeo, curbJointMat);
        slot.position.set(gx + s * 0.11, 0.007, gz);
        streetGroup.add(slot);
      }
    }
  }

  // Pavement contact AO strips (gutter + building plinth)
  const aoStripMat = new THREE.MeshBasicMaterial({
    color: 0x0b0d12,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
  });
  disposables.push(aoStripMat);
  const aoGutterGeo = new THREE.PlaneGeometry(84, 0.42);
  const aoPlinthGeo = new THREE.PlaneGeometry(84, 0.62);
  disposables.push(aoGutterGeo, aoPlinthGeo);

  for (const gz of [7.48, -5.48]) {
    const ao = new THREE.Mesh(aoGutterGeo, aoStripMat);
    ao.rotation.x = -Math.PI / 2;
    ao.position.set(0, 0.002, gz);
    streetGroup.add(ao);
  }
  const aoFarWall = new THREE.Mesh(aoPlinthGeo, aoStripMat);
  aoFarWall.rotation.x = -Math.PI / 2;
  aoFarWall.position.set(0, 0.148, 12.12);
  streetGroup.add(aoFarWall);

  // 7. Actual 3D Multi-Bay Architectural Building Facades along far side (Z >= +12.35)
  // Staggered heights with open sky plaza at X in [-19, -6] so real sunlit/overcast sky shows cleanly on upper-right!
  const glazingTex = createArchitecturalGlazingTexture(THREE);
  disposables.push(glazingTex);
  const glassDarkMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    map: glazingTex,
    roughness: 0.08,
    metalness: 0.14,
    reflectivity: 0.92,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
  });
  const warmShopGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    map: glazingTex,
    emissive: 0x3b2c1a,
    emissiveIntensity: 0.12,
    roughness: 0.10,
    metalness: 0.12,
    clearcoat: 1.0,
    clearcoatRoughness: 0.06,
  });
  const trimMetalMat = new THREE.MeshStandardMaterial({
    color: 0x262c34,
    roughness: 0.40,
    metalness: 0.74,
  });
  const sillConcreteMat = new THREE.MeshStandardMaterial({
    color: 0xc2c0b8,
    roughness: 0.80,
    metalness: 0.04,
  });
  const awningFabricMat = new THREE.MeshStandardMaterial({
    color: 0x233340,
    roughness: 0.82,
    metalness: 0.05,
  });
  const awningTerracottaMat = new THREE.MeshStandardMaterial({
    color: 0x52312a,
    roughness: 0.84,
    metalness: 0.04,
  });
  const darkPierMat = new THREE.MeshStandardMaterial({
    color: 0x2e343e,
    roughness: 0.82,
    metalness: 0.06,
  });
  disposables.push(glassDarkMat, warmShopGlassMat, trimMetalMat, sillConcreteMat, darkPierMat, awningFabricMat, awningTerracottaMat);

  // Screen-left (+X >= -2) uses rich dark slate stone facades for >= 10:1 Beat-0 hero copy contrast;
  // Screen-right (-19..-6) steps down to a low 3.6m glass transit pavilion so real sky & clouds/overcast frame the VF 9 roof!
  const buildingSpecs = [
    { xCenter: -27.5, width: 14.0, height: 10.6, depth: 7.5, color: '#6b727a', floors: 3, awning: awningFabricMat, darkTrim: false },
    { xCenter: -13.0, width: 12.0, height: 3.6, depth: 6.4, color: '#47505c', floors: 1, awning: awningFabricMat, darkTrim: true },
    { xCenter: 0.5, width: 13.8, height: 10.8, depth: 7.8, color: '#2b323c', floors: 3, awning: awningFabricMat, darkTrim: true },
    { xCenter: 14.4, width: 13.4, height: 13.8, depth: 8.6, color: '#313844', floors: 4, awning: null, darkTrim: true },
    { xCenter: 28.0, width: 13.8, height: 11.2, depth: 7.5, color: '#6c7178', floors: 3, awning: awningTerracottaMat, darkTrim: false },
  ];

  const facadeMaterials = [];
  for (let bIdx = 0; bIdx < buildingSpecs.length; bIdx += 1) {
    const spec = buildingSpecs[bIdx];
    const tex = createFacadePlasterTexture(THREE, spec.color, bIdx * 113);
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: tex,
      roughness: 0.86,
      metalness: 0.04,
    });
    facadeMaterials.push(mat);
    disposables.push(tex, mat);

    const zFront = 12.35;
    const bGroup = new THREE.Group();
    bGroup.name = `street_building_${bIdx}`;
    streetGroup.add(bGroup);

    // Main building volume recessed behind pilasters/piers
    const bodyGeo = new THREE.BoxGeometry(spec.width - 0.12, spec.height, spec.depth);
    const bodyMesh = new THREE.Mesh(bodyGeo, mat);
    bodyMesh.position.set(spec.xCenter, 0.145 + spec.height * 0.5, zFront + spec.depth * 0.5 + 0.18);
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    bGroup.add(bodyMesh);
    streetOccluders.push(bodyMesh);
    disposables.push(bodyGeo);

    // Ground floor stone plinth piers framing recessed storefront bays
    const pierMat = spec.darkTrim ? darkPierMat : sillConcreteMat;
    const bays = 3;
    const baySpan = (spec.width - 0.8) / bays;
    const pierH = Math.min(3.45, spec.height - 0.25);
    const pierGeo = new THREE.BoxGeometry(0.68, pierH, 0.38);
    disposables.push(pierGeo);
    for (let p = 0; p <= bays; p += 1) {
      const px = spec.xCenter - (spec.width - 0.8) * 0.5 + p * baySpan;
      const pier = new THREE.Mesh(pierGeo, pierMat);
      pier.position.set(px, 0.145 + pierH * 0.5, zFront);
      pier.castShadow = true;
      pier.receiveShadow = true;
      bGroup.add(pier);
      streetOccluders.push(pier);
    }

    // Shopfront dark curtain-wall glazing, horizontal transom, & vertical mullions
    const glassH = Math.min(2.85, pierH - 0.25);
    const shopGlassGeo = new THREE.BoxGeometry(baySpan - 0.72, glassH, 0.06);
    const doorFrameGeo = new THREE.BoxGeometry(1.15, Math.min(2.38, glassH), 0.14);
    const mullionGeo = new THREE.BoxGeometry(0.06, glassH, 0.12);
    const transomGeo = new THREE.BoxGeometry(baySpan - 0.72, 0.07, 0.12);
    disposables.push(shopGlassGeo, doorFrameGeo, mullionGeo, transomGeo);

    for (let b = 0; b < bays; b += 1) {
      const bx = spec.xCenter - (spec.width - 0.8) * 0.5 + (b + 0.5) * baySpan;
      const sg = new THREE.Mesh(shopGlassGeo, warmShopGlassMat);
      sg.position.set(bx, 0.145 + glassH * 0.5 + 0.12, zFront + 0.14);
      bGroup.add(sg);

      if (b === 1) {
        const df = new THREE.Mesh(doorFrameGeo, trimMetalMat);
        df.position.set(bx, 0.145 + Math.min(2.38, glassH) * 0.5, zFront + 0.10);
        bGroup.add(df);
      }
      const mulL = new THREE.Mesh(mullionGeo, trimMetalMat);
      mulL.position.set(bx - (baySpan - 0.8) * 0.26, 0.145 + glassH * 0.5 + 0.12, zFront + 0.11);
      bGroup.add(mulL);
      const mulR = new THREE.Mesh(mullionGeo, trimMetalMat);
      mulR.position.set(bx + (baySpan - 0.8) * 0.26, 0.145 + glassH * 0.5 + 0.12, zFront + 0.11);
      bGroup.add(mulR);
      const tr = new THREE.Mesh(transomGeo, trimMetalMat);
      tr.position.set(bx, 0.145 + glassH * 0.78, zFront + 0.11);
      bGroup.add(tr);
    }

    // Ground floor fascia / cornice band
    const fasciaY = Math.min(3.84, spec.height - 0.15);
    const fasciaGeo = new THREE.BoxGeometry(spec.width, 0.42, 0.48);
    const fascia = new THREE.Mesh(fasciaGeo, spec.darkTrim ? darkPierMat : sillConcreteMat);
    fascia.position.set(spec.xCenter, 0.145 + fasciaY, zFront - 0.04);
    fascia.castShadow = true;
    bGroup.add(fascia);
    streetOccluders.push(fascia);
    disposables.push(fasciaGeo);

    // Optional cantilevered awning over shopfront
    if (spec.awning) {
      const awnGeo = new THREE.BoxGeometry(spec.width * 0.68, 0.12, 1.25);
      const awn = new THREE.Mesh(awnGeo, spec.awning);
      awn.position.set(spec.xCenter, 0.145 + Math.min(3.22, fasciaY - 0.25), zFront - 0.56);
      awn.rotation.x = 0.18;
      awn.castShadow = true;
      bGroup.add(awn);
      streetOccluders.push(awn);
      disposables.push(awnGeo);
    }

    // Upper floor recessed window reveals + sills + mullions
    if (spec.floors > 1) {
      const winW = 1.65;
      const winH = 1.85;
      const winGlassGeo = new THREE.BoxGeometry(winW, winH, 0.06);
      const sillGeo = new THREE.BoxGeometry(winW + 0.24, 0.12, 0.24);
      const headerGeo = new THREE.BoxGeometry(winW + 0.18, 0.14, 0.20);
      const frameSideGeo = new THREE.BoxGeometry(0.11, winH, 0.20);
      disposables.push(winGlassGeo, sillGeo, headerGeo, frameSideGeo);

      const upperCols = Math.max(3, Math.floor(spec.width / 2.8));
      for (let f = 1; f < spec.floors; f += 1) {
        const wy = 0.145 + 4.05 + (f - 1) * 3.15 + 1.45;
        if (wy + 1.2 > spec.height + 0.145) continue;
        for (let col = 0; col < upperCols; col += 1) {
          const wx = spec.xCenter - spec.width * 0.36 + (col / Math.max(1, upperCols - 1)) * (spec.width * 0.72);
          const wg = new THREE.Mesh(winGlassGeo, glassDarkMat);
          wg.position.set(wx, wy, zFront + 0.16);
          bGroup.add(wg);

          const sill = new THREE.Mesh(sillGeo, pierMat);
          sill.position.set(wx, wy - winH * 0.5 - 0.06, zFront + 0.06);
          bGroup.add(sill);

          const hdr = new THREE.Mesh(headerGeo, pierMat);
          hdr.position.set(wx, wy + winH * 0.5 + 0.07, zFront + 0.08);
          bGroup.add(hdr);

          const fL = new THREE.Mesh(frameSideGeo, trimMetalMat);
          fL.position.set(wx - winW * 0.5 - 0.04, wy, zFront + 0.10);
          bGroup.add(fL);
          const fR = new THREE.Mesh(frameSideGeo, trimMetalMat);
          fR.position.set(wx + winW * 0.5 + 0.04, wy, zFront + 0.10);
          bGroup.add(fR);
        }
      }
    }

    // Roof cornice parapet
    const corniceGeo = new THREE.BoxGeometry(spec.width + 0.22, 0.44, 0.52);
    const cornice = new THREE.Mesh(corniceGeo, spec.darkTrim ? darkPierMat : sillConcreteMat);
    cornice.position.set(spec.xCenter, 0.145 + spec.height + 0.12, zFront - 0.04);
    bGroup.add(cornice);
    disposables.push(corniceGeo);
  }

  // Low-profile architectural courtyard / recessed gallery wall on camera-side (-Z <= -10.35)
  // Kept <= 2.6 m tall so it never interferes with elevated BEV (Beat 3) while providing believable rear-right architectural depth & occlusion!
  const nearWallGeo = new THREE.BoxGeometry(72, 2.35, 0.65);
  const nearWallCapGeo = new THREE.BoxGeometry(72, 0.14, 0.82);
  const nearWall = new THREE.Mesh(nearWallGeo, darkPierMat);
  nearWall.name = 'street_near_courtyard_wall';
  nearWall.position.set(0, 0.145 + 1.175, -10.55);
  nearWall.receiveShadow = true;
  streetGroup.add(nearWall);
  streetOccluders.push(nearWall);

  const nearWallCap = new THREE.Mesh(nearWallCapGeo, trimMetalMat);
  nearWallCap.position.set(0, 0.145 + 2.42, -10.55);
  streetGroup.add(nearWallCap);
  disposables.push(nearWallGeo, nearWallCapGeo);

  const nearPilasterGeo = new THREE.BoxGeometry(0.54, 2.46, 0.34);
  const nearRecessGeo = new THREE.BoxGeometry(3.4, 1.55, 0.08);
  disposables.push(nearPilasterGeo, nearRecessGeo);
  for (let nx = -27; nx <= 27; nx += 4.5) {
    const np = new THREE.Mesh(nearPilasterGeo, sillConcreteMat);
    np.position.set(nx, 0.145 + 1.23, -10.16);
    np.receiveShadow = true;
    streetGroup.add(np);
    streetOccluders.push(np);

    const nr = new THREE.Mesh(nearRecessGeo, glassDarkMat);
    nr.position.set(nx + 2.25, 0.145 + 1.28, -10.20);
    streetGroup.add(nr);
  }

  // Distant horizon architectural blocks closing off street ends (X = +/-52 m)
  const distBlockGeo = new THREE.BoxGeometry(10, 14, 34);
  const distBlockMat = new THREE.MeshStandardMaterial({ color: 0x737b85, roughness: 0.9 });
  disposables.push(distBlockGeo, distBlockMat);
  for (const dx of [-52, 52]) {
    const db = new THREE.Mesh(distBlockGeo, distBlockMat);
    db.position.set(dx, 7.0, 2.0);
    streetGroup.add(db);
  }

  // 8. Street Furniture: Bollards & Slender Streetlamp Poles (solid occluders!)
  const bollardGeo = new THREE.CylinderGeometry(0.11, 0.12, 0.86, 12);
  const bollardCapGeo = new THREE.CylinderGeometry(0.112, 0.112, 0.07, 12);
  const bollardReflectMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.32, metalness: 0.25 });
  disposables.push(bollardGeo, bollardCapGeo, bollardReflectMat);

  // Bollards kept clear of Beat-0 desktop/mobile foreground sightline (X in [-7.5, +7.5]) and Beat-3 BEV asphalt lane
  for (const bx of [-14.0, -8.8, 8.6, 14.5, 19.5]) {
    for (const bz of [8.15, -6.08]) {
      const bol = new THREE.Mesh(bollardGeo, trimMetalMat);
      bol.name = `street_bollard_${bx}_${bz > 0 ? 'R' : 'L'}`;
      bol.position.set(bx, 0.145 + 0.43, bz);
      bol.castShadow = true;
      bol.receiveShadow = true;
      streetGroup.add(bol);
      streetOccluders.push(bol);

      const bCap = new THREE.Mesh(bollardCapGeo, bollardReflectMat);
      bCap.position.set(bx, 0.145 + 0.72, bz);
      streetGroup.add(bCap);
    }
  }

  const poleGeo = new THREE.CylinderGeometry(0.065, 0.095, 5.8, 10);
  const armGeo = new THREE.BoxGeometry(0.08, 0.08, 1.65);
  const headGeo = new THREE.BoxGeometry(0.28, 0.09, 0.56);
  const lampGlowMat = new THREE.MeshStandardMaterial({
    color: 0xfff5e4,
    emissive: 0xffe4b8,
    emissiveIntensity: 0.18,
    roughness: 0.25,
  });
  disposables.push(poleGeo, armGeo, headGeo, lampGlowMat);

  for (const lx of [-18.5, -2.5, 13.5, 28.0]) {
    const pole = new THREE.Mesh(poleGeo, trimMetalMat);
    pole.name = `street_lamp_pole_${lx}`;
    pole.position.set(lx, 0.145 + 2.9, 8.35);
    pole.castShadow = true;
    streetGroup.add(pole);
    streetOccluders.push(pole);

    const arm = new THREE.Mesh(armGeo, trimMetalMat);
    arm.position.set(lx, 0.145 + 5.76, 7.56);
    streetGroup.add(arm);

    const head = new THREE.Mesh(headGeo, trimMetalMat);
    head.position.set(lx, 0.145 + 5.72, 6.82);
    streetGroup.add(head);

    const glow = new THREE.Mesh(new THREE.PlaneGeometry(0.22, 0.44), lampGlowMat);
    glow.rotation.x = Math.PI / 2;
    glow.position.set(lx, 0.145 + 5.67, 6.82);
    streetGroup.add(glow);
    disposables.push(glow.geometry);
  }

  // 9. Localized Mid-Ground 3D Rain-Streak Lines (no full-screen GPU shader; stops on idle!)
  const rainCount = 150;
  const rainSeeds = [];
  const rainPositions = new Float32Array(rainCount * 6);
  for (let i = 0; i < rainCount; i += 1) {
    const rx = -14 + (((i * 7919) % 280) / 280) * 30;
    const ry = 0.35 + (((i * 3571) % 200) / 200) * 6.4;
    const rz = -3.8 + (((i * 104729) % 240) / 240) * 13.5;
    const len = 0.42 + (i % 4) * 0.11;
    rainSeeds.push({ x: rx, y: ry, z: rz, len, speed: 9.5 + (i % 5) * 1.4 });
    const o = i * 6;
    rainPositions[o] = rx;
    rainPositions[o + 1] = ry;
    rainPositions[o + 2] = rz;
    rainPositions[o + 3] = rx - 0.06 * len;
    rainPositions[o + 4] = ry - len;
    rainPositions[o + 5] = rz + 0.03 * len;
  }
  const rainGeo = new THREE.BufferGeometry();
  const rainPosAttr = new THREE.BufferAttribute(rainPositions, 3);
  rainGeo.setAttribute('position', rainPosAttr);
  const rainMat = new THREE.LineBasicMaterial({
    color: 0xd4e2f0,
    transparent: true,
    opacity: 0,
    depthWrite: false,
  });
  const rainObj = new THREE.LineSegments(rainGeo, rainMat);
  rainObj.name = 'vf9_urban_rain_streaks';
  rainObj.visible = false;
  rainObj.renderOrder = 14;
  streetGroup.add(rainObj);
  disposables.push(rainGeo, rainMat);

  // 10. Rain Droplet Normal Texture for VF 9 Glass
  const dropletNormalTex = createRainDropletNormalTexture(THREE);
  disposables.push(dropletNormalTex);

  const attachVehicleGlassMaterials = (vf9Root) => {
    vehicleGlassSnapshots.length = 0;
    if (!vf9Root) return;
    vf9Root.traverse((node) => {
      if (!node.isMesh || !node.material) return;
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      for (const m of mats) {
        const nameLower = `${m.name || ''} ${node.name || ''}`.toLowerCase();
        if (nameLower.includes('glass') || nameLower.includes('windshield') || nameLower.includes('window')) {
          if (vehicleGlassSnapshots.some((s) => s.mat === m)) continue;
          vehicleGlassSnapshots.push({
            mat: m,
            origNormalMap: m.normalMap || null,
            origNormalScale: m.normalScale ? m.normalScale.clone() : new THREE.Vector2(1, 1),
            origRoughness: Number.isFinite(m.roughness) ? m.roughness : 0.06,
          });
        }
      }
    });
  };

  let currentWetness = -1;
  let rainPhase = 0;

  const updateWeather = (progress, { reducedMotion = false, weatherOverride = null, rainDt = 0 } = {}) => {
    const wetness = computeWeatherWetness(progress, weatherOverride);
    const rainAnimActive = !reducedMotion && wetness > 0.15 && rainDt > 0;

    if (rainAnimActive) {
      rainPhase += rainDt;
      const arr = rainPosAttr.array;
      for (let i = 0; i < rainCount; i += 1) {
        const s = rainSeeds[i];
        const yFall = ((s.y - rainPhase * s.speed) % 6.4 + 6.4) % 6.4 + 0.25;
        const xShift = ((s.x - rainPhase * 0.55) + 14 + 30) % 30 - 14;
        const o = i * 6;
        arr[o] = xShift;
        arr[o + 1] = yFall;
        arr[o + 2] = s.z;
        arr[o + 3] = xShift - 0.06 * s.len;
        arr[o + 4] = yFall - s.len;
        arr[o + 5] = s.z + 0.03 * s.len;
      }
      rainPosAttr.needsUpdate = true;
    }

    if (Math.abs(wetness - currentWetness) < 1e-4 && !rainAnimActive) {
      return wetness;
    }
    currentWetness = wetness;

    // Update sky, fog & pavement shader uniforms
    sky.uniforms.uWetness.value = wetness;
    roadUniforms.uWetness.value = wetness;

    sceneFog.color.copy(dryFogColor).lerp(wetFogColor, wetness);
    sceneFog.density = lerp(0.0085, 0.0155, wetness);

    // Light crossfade: warm crisp sun -> cool overcast diffuse
    sunKeyLight.color.setHex(0xfff7e8).lerp(new THREE.Color(0xcbd7e5), wetness);
    sunKeyLight.intensity = lerp(1.85, 0.92, wetness);
    skyBounceLight.color.setHex(0xd9e8f8).lerp(new THREE.Color(0xa6b8cc), wetness);
    skyBounceLight.intensity = lerp(0.68, 0.98, wetness);
    flankFillLight.intensity = lerp(0.78, 0.94, wetness);
    backRimLight.intensity = lerp(0.60, 0.56, wetness);
    hemiLight.color.setHex(0xbcd7f4).lerp(new THREE.Color(0x8899ad), wetness);
    hemiLight.groundColor.setHex(0x3f434a).lerp(new THREE.Color(0x232830), wetness);
    hemiLight.intensity = lerp(0.62, 0.86, wetness);

    // Sidewalk & streetlight subtle wetness response (storefronts stay architectural smoked glazing, never tan cardboard)
    concreteMat.color.setHex(0xc2c4be).lerp(new THREE.Color(0x828689), wetness * 0.72);
    concreteMat.roughness = lerp(0.88, 0.44, wetness);
    curbConcreteMat.color.setHex(0xb0b2ac).lerp(new THREE.Color(0x767a7d), wetness * 0.72);
    curbConcreteMat.roughness = lerp(0.84, 0.42, wetness);
    lampGlowMat.emissiveIntensity = lerp(0.16, 1.25, wetness);
    warmShopGlassMat.emissiveIntensity = lerp(0.08, 0.28, wetness);

    // Swap PMREM cleanly around midpoint while light intensity carries smooth continuity
    if (dryEnvRT && wetEnvRT) {
      const targetEnv = wetness >= 0.45 ? wetEnvRT.texture : dryEnvRT.texture;
      if (scene.environment !== targetEnv) {
        scene.environment = targetEnv;
      }
      scene.environmentIntensity = lerp(1.12, 0.96, wetness);
    }

    // Windshield / glass rain droplets
    const showDroplets = wetness > 0.12;
    for (const snap of vehicleGlassSnapshots) {
      const m = snap.mat;
      if (showDroplets) {
        if (m.normalMap !== dropletNormalTex) {
          m.normalMap = dropletNormalTex;
          m.needsUpdate = true;
        }
        const dropStrength = smoothstep(0.12, 0.85, wetness) * 0.34;
        if (m.normalScale) m.normalScale.set(dropStrength, dropStrength);
        m.roughness = lerp(snap.origRoughness, Math.min(0.18, snap.origRoughness + 0.08), wetness);
      } else {
        if (m.normalMap !== snap.origNormalMap) {
          m.normalMap = snap.origNormalMap;
          m.needsUpdate = true;
        }
        if (m.normalScale && snap.origNormalScale) {
          m.normalScale.copy(snap.origNormalScale);
        }
        m.roughness = snap.origRoughness;
      }
    }

    // Localized 3D rain streaks (suppressed under reduced-motion)
    const rainAlpha = reducedMotion ? 0 : smoothstep(0.28, 0.72, wetness) * 0.52;
    rainObj.visible = rainAlpha > 0.01;
    rainMat.opacity = rainAlpha;

    return wetness;
  };

  return {
    streetGroup,
    streetOccluders,
    texturesReadyPromise,
    attachVehicleGlassMaterials,
    updateWeather,
    getWeatherState() {
      return {
        wetness: Number(Math.max(0, currentWetness).toFixed(4)),
        rainStreaksVisible: Boolean(rainObj.visible),
        roadRoughnessDry: 0.86,
        roadRoughnessPuddleMin: 0.12,
        occluderCount: streetOccluders.length,
      };
    },
    dispose() {
      for (const snap of vehicleGlassSnapshots) {
        if (snap.mat.normalMap === dropletNormalTex) {
          snap.mat.normalMap = snap.origNormalMap;
          snap.mat.needsUpdate = true;
        }
        snap.mat.roughness = snap.origRoughness;
      }
      if (ownsEnvRT) {
        if (dryEnvRT) dryEnvRT.dispose();
        if (wetEnvRT) wetEnvRT.dispose();
      }
      for (const d of disposables) {
        if (d && typeof d.dispose === 'function') d.dispose();
      }
      scene.fog = null;
      if (streetGroup.parent) streetGroup.parent.remove(streetGroup);
      if (sky.mesh.parent) sky.mesh.parent.remove(sky.mesh);
    },
  };
}


/**
 * Build a compact median-split BVH over world-space triangles of ego + street occluders
 * for exact deterministic nearest-hit LiDAR & RGB camera ray clipping.
 */
export function buildOcclusionBvh(THREE, egoMeshes = [], streetMeshes = [], excludeMeshes = new Set()) {
  const chunks = [];
  let totalTris = 0;
  const v0 = new THREE.Vector3();
  const v1 = new THREE.Vector3();
  const v2 = new THREE.Vector3();

  const collectFromList = (list, kind) => {
    for (const mesh of list) {
      if (!mesh || !mesh.isMesh || !mesh.geometry || excludeMeshes.has(mesh)) continue;
      mesh.updateMatrixWorld(true);
      const posAttr = mesh.geometry.getAttribute('position');
      if (!posAttr || posAttr.count < 3) continue;
      const index = mesh.geometry.getIndex();
      const count = index ? index.count : posAttr.count;
      const triCount = Math.floor(count / 3);
      if (triCount <= 0) continue;
      chunks.push({ mesh, posAttr, index, triCount, kind });
      totalTris += triCount;
    }
  };

  collectFromList(egoMeshes, 1);
  collectFromList(streetMeshes, 2);

  if (totalTris === 0) {
    return null;
  }

  const triVerts = new Float32Array(totalTris * 9);
  const triKind = new Uint8Array(totalTris);
  const triCenter = new Float32Array(totalTris * 3);
  const triMin = new Float32Array(totalTris * 3);
  const triMax = new Float32Array(totalTris * 3);
  const triOrder = new Int32Array(totalTris);

  let writeIdx = 0;
  for (const ch of chunks) {
    const { mesh, posAttr, index, triCount, kind } = ch;
    const mat = mesh.matrixWorld;
    for (let t = 0; t < triCount; t += 1) {
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
      v0.fromBufferAttribute(posAttr, i0).applyMatrix4(mat);
      v1.fromBufferAttribute(posAttr, i1).applyMatrix4(mat);
      v2.fromBufferAttribute(posAttr, i2).applyMatrix4(mat);

      const o9 = writeIdx * 9;
      triVerts[o9] = v0.x; triVerts[o9 + 1] = v0.y; triVerts[o9 + 2] = v0.z;
      triVerts[o9 + 3] = v1.x; triVerts[o9 + 4] = v1.y; triVerts[o9 + 5] = v1.z;
      triVerts[o9 + 6] = v2.x; triVerts[o9 + 7] = v2.y; triVerts[o9 + 8] = v2.z;

      const o3 = writeIdx * 3;
      const mnX = Math.min(v0.x, v1.x, v2.x);
      const mnY = Math.min(v0.y, v1.y, v2.y);
      const mnZ = Math.min(v0.z, v1.z, v2.z);
      const mxX = Math.max(v0.x, v1.x, v2.x);
      const mxY = Math.max(v0.y, v1.y, v2.y);
      const mxZ = Math.max(v0.z, v1.z, v2.z);
      triMin[o3] = mnX; triMin[o3 + 1] = mnY; triMin[o3 + 2] = mnZ;
      triMax[o3] = mxX; triMax[o3 + 1] = mxY; triMax[o3 + 2] = mxZ;
      triCenter[o3] = (mnX + mxX) * 0.5;
      triCenter[o3 + 1] = (mnY + mxY) * 0.5;
      triCenter[o3 + 2] = (mnZ + mxZ) * 0.5;

      triKind[writeIdx] = kind;
      triOrder[writeIdx] = writeIdx;
      writeIdx += 1;
    }
  }

  const maxNodes = totalTris * 2;
  const nodeBounds = new Float32Array(maxNodes * 6);
  const nodeLeft = new Int32Array(maxNodes).fill(-1);
  const nodeRight = new Int32Array(maxNodes).fill(-1);
  const nodeStart = new Int32Array(maxNodes);
  const nodeCount = new Int32Array(maxNodes);
  let nextNode = 0;

  const buildNode = (start, count) => {
    const id = nextNode;
    nextNode += 1;
    let mnX = Infinity; let mnY = Infinity; let mnZ = Infinity;
    let mxX = -Infinity; let mxY = -Infinity; let mxZ = -Infinity;
    let cMnX = Infinity; let cMnY = Infinity; let cMnZ = Infinity;
    let cMxX = -Infinity; let cMxY = -Infinity; let cMxZ = -Infinity;

    for (let i = start; i < start + count; i += 1) {
      const ti = triOrder[i] * 3;
      if (triMin[ti] < mnX) mnX = triMin[ti];
      if (triMin[ti + 1] < mnY) mnY = triMin[ti + 1];
      if (triMin[ti + 2] < mnZ) mnZ = triMin[ti + 2];
      if (triMax[ti] > mxX) mxX = triMax[ti];
      if (triMax[ti + 1] > mxY) mxY = triMax[ti + 1];
      if (triMax[ti + 2] > mxZ) mxZ = triMax[ti + 2];

      const cx = triCenter[ti];
      const cy = triCenter[ti + 1];
      const cz = triCenter[ti + 2];
      if (cx < cMnX) cMnX = cx;
      if (cy < cMnY) cMnY = cy;
      if (cz < cMnZ) cMnZ = cz;
      if (cx > cMxX) cMxX = cx;
      if (cy > cMxY) cMxY = cy;
      if (cz > cMxZ) cMxZ = cz;
    }

    const bo = id * 6;
    nodeBounds[bo] = mnX; nodeBounds[bo + 1] = mnY; nodeBounds[bo + 2] = mnZ;
    nodeBounds[bo + 3] = mxX; nodeBounds[bo + 4] = mxY; nodeBounds[bo + 5] = mxZ;

    if (count <= 8) {
      nodeStart[id] = start;
      nodeCount[id] = count;
      return id;
    }

    const spanX = cMxX - cMnX;
    const spanY = cMxY - cMnY;
    const spanZ = cMxZ - cMnZ;
    const axis = spanX >= spanY && spanX >= spanZ ? 0 : spanY >= spanZ ? 1 : 2;
    const midVal = axis === 0 ? (cMnX + cMxX) * 0.5 : axis === 1 ? (cMnY + cMxY) * 0.5 : (cMnZ + cMxZ) * 0.5;

    let lo = start;
    let hi = start + count - 1;
    while (lo <= hi) {
      const cVal = triCenter[triOrder[lo] * 3 + axis];
      if (cVal < midVal) {
        lo += 1;
      } else {
        const tmp = triOrder[lo];
        triOrder[lo] = triOrder[hi];
        triOrder[hi] = tmp;
        hi -= 1;
      }
    }

    let leftCount = lo - start;
    if (leftCount === 0 || leftCount === count) {
      leftCount = Math.floor(count / 2);
    }

    nodeStart[id] = 0;
    nodeCount[id] = 0;
    nodeLeft[id] = buildNode(start, leftCount);
    nodeRight[id] = buildNode(start + leftCount, count - leftCount);
    return id;
  };

  buildNode(0, totalTris);

  return {
    totalTris,
    nodeBounds,
    nodeLeft,
    nodeRight,
    nodeStart,
    nodeCount,
    triOrder,
    triVerts,
    triKind,
  };
}

const _bvhStack = new Int32Array(128);

export function castOcclusionRay(bvh, ox, oy, oz, dx, dy, dz, maxDist = 16.0, minDist = 0.06, groundY = 0.015) {
  let bestT = maxDist;
  let bestKind = 0; // 0=none, 1=ego, 2=street, 3=ground

  if (dy < -1e-4) {
    const tGround = (groundY - oy) / dy;
    if (tGround >= minDist && tGround < bestT) {
      bestT = tGround;
      bestKind = 3;
    }
  }

  if (bvh) {
    const invDx = Math.abs(dx) > 1e-8 ? 1 / dx : 1e8;
    const invDy = Math.abs(dy) > 1e-8 ? 1 / dy : 1e8;
    const invDz = Math.abs(dz) > 1e-8 ? 1 / dz : 1e8;
    const { nodeBounds, nodeLeft, nodeRight, nodeStart, nodeCount, triOrder, triVerts, triKind } = bvh;

    let sp = 0;
    _bvhStack[sp++] = 0;
    while (sp > 0) {
      const nid = _bvhStack[--sp];
      const bo = nid * 6;
      const t1x = (nodeBounds[bo] - ox) * invDx;
      const t2x = (nodeBounds[bo + 3] - ox) * invDx;
      const t1y = (nodeBounds[bo + 1] - oy) * invDy;
      const t2y = (nodeBounds[bo + 4] - oy) * invDy;
      const t1z = (nodeBounds[bo + 2] - oz) * invDz;
      const t2z = (nodeBounds[bo + 5] - oz) * invDz;

      const tmin = Math.max(Math.min(t1x, t2x), Math.min(t1y, t2y), Math.min(t1z, t2z), minDist);
      const tmax = Math.min(Math.max(t1x, t2x), Math.max(t1y, t2y), Math.max(t1z, t2z), bestT);
      if (tmax < tmin) continue;

      const cnt = nodeCount[nid];
      if (cnt > 0) {
        const start = nodeStart[nid];
        for (let i = start; i < start + cnt; i += 1) {
          const ti = triOrder[i];
          const o9 = ti * 9;
          const ax = triVerts[o9]; const ay = triVerts[o9 + 1]; const az = triVerts[o9 + 2];
          const e1x = triVerts[o9 + 3] - ax; const e1y = triVerts[o9 + 4] - ay; const e1z = triVerts[o9 + 5] - az;
          const e2x = triVerts[o9 + 6] - ax; const e2y = triVerts[o9 + 7] - ay; const e2z = triVerts[o9 + 8] - az;

          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (det > -1e-7 && det < 1e-7) continue;

          const invDet = 1 / det;
          const tx = ox - ax; const ty = oy - ay; const tz = oz - az;
          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0 || u > 1) continue;

          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0 || u + v > 1) continue;

          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t >= minDist && t < bestT) {
            bestT = t;
            bestKind = triKind[ti];
          }
        }
      } else {
        const l = nodeLeft[nid];
        const r = nodeRight[nid];
        if (l >= 0) _bvhStack[sp++] = l;
        if (r >= 0) _bvhStack[sp++] = r;
      }
    }
  }

  const kindLabel = bestKind === 1 ? 'ego' : bestKind === 2 ? 'street' : bestKind === 3 ? 'ground' : 'none';
  return {
    dist: bestT,
    kind: kindLabel,
    hitEgo: bestKind === 1,
    hitStreet: bestKind === 2,
    hitGround: bestKind === 3,
    point: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT],
  };
}

export function computeOccludedLidarData(bvh, emitterPos, options = {}) {
  const nAz = options.nAz || 360;
  const fanMaxRange = options.fanMaxRange || 14.0;
  const pointMaxRange = options.pointMaxRange || 16.5;
  const fanElevRad = ((-6.2) * Math.PI) / 180;
  const cosFan = Math.cos(fanElevRad);
  const sinFan = Math.sin(fanElevRad);

  const fanDists = new Float32Array(nAz);
  const fanStartDists = new Float32Array(nAz);
  const fanStopDists = new Float32Array(nAz);
  const fanStartY = new Float32Array(nAz);
  const fanStopY = new Float32Array(nAz);
  const fanValid = new Uint8Array(nAz);
  const fanHitKinds = new Uint8Array(nAz); // 0=none,1=ego,2=street,3=ground
  let fanEgoClipped = 0;
  let fanStreetClipped = 0;

  const elevSweepCheckDeg = [-2.5, -4.0, -5.5, -7.0, -8.5, -10.0, -11.0, -12.0, -13.0, -14.0, -15.5, -17.5, -20.5, -24.0, -29.0];

  for (let a = 0; a < nAz; a += 1) {
    const theta = (a / nAz) * Math.PI * 2;
    const dirX = Math.cos(theta);
    const dirZ = -Math.sin(theta);

    const dx = dirX * cosFan;
    const dy = sinFan;
    const dz = dirZ * cosFan;
    const hit = castOcclusionRay(bvh, emitterPos[0], emitterPos[1], emitterPos[2], dx, dy, dz, fanMaxRange, 0.14, 0.02);
    const safeDist = hit.kind !== 'none' ? Math.max(0.14, hit.dist - 0.025) : fanMaxRange;
    fanDists[a] = safeDist;
    fanHitKinds[a] = hit.hitEgo ? 1 : hit.hitStreet ? 2 : hit.hitGround ? 3 : 0;
    if (hit.hitEgo) fanEgoClipped += 1;
    if (hit.hitStreet) fanStreetClipped += 1;

    // Determine unobstructed ground-plane sweep span strictly OUTSIDE ego body footprint.
    // Only vertical obstacles above sidewalk height (y > 0.30 m: bollards, walls, facades) truncate the sweep stop;
    // ground-level road, curbs, and sidewalk slabs (y <= 0.30 m) form the visible sweep floor.
    let minClearHoriz = Infinity;
    let maxClearHoriz = 0;
    let minClearY = 0.032;
    let maxClearY = 0.032;
    let wallStop = fanMaxRange;
    for (let e = 0; e < elevSweepCheckDeg.length; e += 1) {
      const elRad = (elevSweepCheckDeg[e] * Math.PI) / 180;
      const cEl = Math.cos(elRad);
      const sEl = Math.sin(elRad);
      const h = castOcclusionRay(bvh, emitterPos[0], emitterPos[1], emitterPos[2], dirX * cEl, sEl, dirZ * cEl, fanMaxRange, 0.14, 0.02);
      if (h.hitEgo) continue;
      if (h.kind === 'ground' || h.kind === 'street') {
        const horiz = Math.hypot(h.point[0] - emitterPos[0], h.point[2] - emitterPos[2]);
        // Must sit strictly outside the ego VF 9 planform (X in [-2.68, 2.68], Z in [-1.22, 1.22])
        if (Math.abs(h.point[0]) > 2.68 || Math.abs(h.point[2]) > 1.22) {
          if (h.hitStreet && h.point[1] > 0.30) {
            if (horiz < wallStop) wallStop = horiz;
          } else {
            const hy = Math.max(0.032, h.point[1] + 0.026);
            if (horiz < minClearHoriz) {
              minClearHoriz = horiz;
              minClearY = hy;
            }
            if (horiz > maxClearHoriz) {
              maxClearHoriz = horiz;
              maxClearY = hy;
            }
          }
        }
      }
    }

    if (Number.isFinite(minClearHoriz)) {
      const stopH = Math.min(fanMaxRange, wallStop, Math.max(maxClearHoriz, wallStop < fanMaxRange ? wallStop : maxClearHoriz));
      if (stopH > minClearHoriz + 0.35) {
        fanStartDists[a] = minClearHoriz + 0.08;
        fanStopDists[a] = Math.max(minClearHoriz + 0.08, stopH - 0.04);
        fanStartY[a] = minClearY;
        fanStopY[a] = maxClearY;
        fanValid[a] = 1;
      }
    }
  }

  // Multi-channel 3D LiDAR point cloud returns: strictly non-ego ground/curb/bollard/building hits!
  const elevChannelsDeg = [-2.0, -3.5, -5.0, -6.5, -8.2, -10.0, -12.0, -14.5, -17.0, -20.0, -23.5, -27.5, -32.0];
  const pts = [];
  const cols = [];
  const angles = [];
  let pointEgoBlocked = 0;
  let pointStreetReturns = 0;
  let pointGroundReturns = 0;

  for (let c = 0; c < elevChannelsDeg.length; c += 1) {
    const elRad = (elevChannelsDeg[c] * Math.PI) / 180;
    const cosEl = Math.cos(elRad);
    const sinEl = Math.sin(elRad);
    const azStep = c % 2 === 0 ? 2 : 3;
    for (let a = 0; a < nAz; a += azStep) {
      const theta = ((a + (c % 2)) / nAz) * Math.PI * 2;
      const dx = Math.cos(theta) * cosEl;
      const dy = sinEl;
      const dz = -Math.sin(theta) * cosEl;
      const hit = castOcclusionRay(bvh, emitterPos[0], emitterPos[1], emitterPos[2], dx, dy, dz, pointMaxRange, 0.14, 0.02);
      if (hit.kind === 'none') continue;
      if (hit.hitEgo) {
        pointEgoBlocked += 1;
        continue; // NEVER paint LiDAR ground/scene return through or on ego body obstructions!
      }
      pts.push(hit.point[0], hit.point[1] + 0.008, hit.point[2]);
      if (hit.hitStreet && hit.point[1] > 0.16) {
        // Curb / bollard / building facade return
        cols.push(0.16, 0.84, 0.78);
        pointStreetReturns += 1;
      } else {
        // Road / sidewalk surface return
        cols.push(0.08, 0.70, 0.64);
        pointGroundReturns += 1;
      }
      angles.push(theta);
    }
  }

  return {
    nAz,
    fanElevRad,
    fanDists,
    fanStartDists,
    fanStopDists,
    fanStartY,
    fanStopY,
    fanValid,
    fanHitKinds,
    pts,
    cols,
    angles,
    diagnostics: {
      fanEgoClipped,
      fanStreetClipped,
      pointEgoBlocked,
      pointStreetReturns,
      pointGroundReturns,
      totalReturns: pts.length / 3,
    },
  };
}

export function computeOccludedCameraFrustum(bvh, origin, spec, options = {}) {
  const cols = options.cols || 41;
  const rows = options.rows || 25;
  const coneMaxD = options.coneMaxD || (spec.channel === 'CAM_BACK' ? 2.55 : 2.95);
  const footMaxD = options.footMaxD || 18.0;
  const nearD = 0.06;
  const jumpThreshold = 0.30;

  const theta = (spec.yawDeg * Math.PI) / 180;
  const fwdX = Math.cos(theta);
  const fwdZ = -Math.sin(theta);
  const rightX = Math.sin(theta);
  const rightZ = Math.cos(theta);

  const halfH = ((spec.hfovDeg * Math.PI) / 180) * 0.5;
  const halfV = ((spec.vfovDeg * Math.PI) / 180) * 0.5;
  const tanH = Math.tan(halfH);
  const tanV = Math.tan(halfV);

  const gridDirs = new Array(rows * cols);
  const coneDists = new Float32Array(rows * cols);
  const egoHits = new Uint8Array(rows * cols);
  const hits = new Array(rows * cols);

  let egoBlockedRays = 0;
  let streetBlockedRays = 0;
  let groundHitRays = 0;

  for (let r = 0; r < rows; r += 1) {
    // r = 0 top (+halfV), r = rows-1 bottom (-halfV)
    const vNorm = 1 - (r / (rows - 1)) * 2;
    const ty = vNorm * tanV;
    for (let c = 0; c < cols; c += 1) {
      const hNorm = (c / (cols - 1)) * 2 - 1;
      const tx = hNorm * tanH;
      const rawX = fwdX + rightX * tx;
      const rawY = ty;
      const rawZ = fwdZ + rightZ * tx;
      const invLen = 1 / Math.hypot(rawX, rawY, rawZ);
      const dx = rawX * invLen;
      const dy = rawY * invLen;
      const dz = rawZ * invLen;

      const idx = r * cols + c;
      gridDirs[idx] = [dx, dy, dz];
      const hit = castOcclusionRay(bvh, origin[0], origin[1], origin[2], dx, dy, dz, footMaxD, 0.09, 0.018);
      hits[idx] = hit;
      egoHits[idx] = hit.hitEgo ? 1 : 0;

      if (hit.hitEgo) egoBlockedRays += 1;
      else if (hit.hitStreet) streetBlockedRays += 1;
      else if (hit.hitGround) groundHitRays += 1;

      const clipD = hit.kind !== 'none' ? Math.max(nearD + 0.02, hit.dist - 0.022) : coneMaxD;
      coneDists[idx] = Math.min(coneMaxD, clipD);
    }
  }

  // Find lowest unobstructed row per column so bottom boundary stays strictly clear of ego body/pillars/hood
  const clearBotRow = new Int32Array(cols);
  for (let c = 0; c < cols; c += 1) {
    let bot = -1;
    for (let r = 0; r < rows; r += 1) {
      if (egoHits[r * cols + c] === 0) {
        bot = r;
      } else {
        break;
      }
    }
    clearBotRow[c] = bot;
  }

  const ptAt = (r, c, dist) => {
    const d = gridDirs[r * cols + c];
    return [origin[0] + d[0] * dist, origin[1] + d[1] * dist, origin[2] + d[2] * dist];
  };

  // Build 3D clipped optical wedge perimeter strips (strictly skipping ego hits & depth jumps > 0.30 m!)
  const wedgeTriPos = [];
  const edgeSegPos = [];

  const pushTri = (a, b, cPt) => {
    wedgeTriPos.push(a[0], a[1], a[2], b[0], b[1], b[2], cPt[0], cPt[1], cPt[2]);
  };
  const pushQuad = (a, b, cPt, d) => {
    pushTri(a, b, cPt);
    pushTri(a, cPt, d);
  };
  const pushEdge = (a, b) => {
    edgeSegPos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
  };

  // Top wall (r = 0, c = 0..cols-2)
  for (let c = 0; c < cols - 1; c += 1) {
    if (egoHits[c] || egoHits[c + 1]) continue;
    const d0 = coneDists[c];
    const d1 = coneDists[c + 1];
    if (Math.abs(d0 - d1) > jumpThreshold) continue;
    const n0 = ptAt(0, c, nearD);
    const n1 = ptAt(0, c + 1, nearD);
    const f0 = ptAt(0, c, d0);
    const f1 = ptAt(0, c + 1, d1);
    pushQuad(n0, n1, f1, f0);
    pushEdge(n0, n1);
    pushEdge(f0, f1);
  }

  // Bottom unobstructed silhouette wall (following clearBotRow[c] above ego body, zero bridging across discontinuities)
  for (let c = 0; c < cols - 1; c += 1) {
    const r0 = clearBotRow[c];
    const r1 = clearBotRow[c + 1];
    if (r0 < 1 || r1 < 1) continue;
    if (Math.abs(r0 - r1) > 1) continue;
    const d0 = coneDists[r0 * cols + c];
    const d1 = coneDists[r1 * cols + c + 1];
    if (Math.abs(d0 - d1) > jumpThreshold) continue;
    const n0 = ptAt(r0, c, nearD);
    const n1 = ptAt(r1, c + 1, nearD);
    const f0 = ptAt(r0, c, d0);
    const f1 = ptAt(r1, c + 1, d1);
    pushQuad(n0, f0, f1, n1);
    pushEdge(n0, n1);
    pushEdge(f0, f1);
  }

  // Left wall (c = 0, contiguous unobstructed rows 0..clearBotRow[0])
  const maxL = clearBotRow[0];
  for (let r = 0; r < maxL; r += 1) {
    if (egoHits[r * cols] || egoHits[(r + 1) * cols]) continue;
    const d0 = coneDists[r * cols];
    const d1 = coneDists[(r + 1) * cols];
    if (Math.abs(d0 - d1) > jumpThreshold) continue;
    const n0 = ptAt(r, 0, nearD);
    const n1 = ptAt(r + 1, 0, nearD);
    const f0 = ptAt(r, 0, d0);
    const f1 = ptAt(r + 1, 0, d1);
    pushQuad(n0, f0, f1, n1);
    pushEdge(n0, n1);
    pushEdge(f0, f1);
  }

  // Right wall (c = cols-1, contiguous unobstructed rows 0..clearBotRow[cRight])
  const cRight = cols - 1;
  const maxR = clearBotRow[cRight];
  for (let r = 0; r < maxR; r += 1) {
    if (egoHits[r * cols + cRight] || egoHits[(r + 1) * cols + cRight]) continue;
    const d0 = coneDists[r * cols + cRight];
    const d1 = coneDists[(r + 1) * cols + cRight];
    if (Math.abs(d0 - d1) > jumpThreshold) continue;
    const n0 = ptAt(r, cRight, nearD);
    const n1 = ptAt(r + 1, cRight, nearD);
    const f0 = ptAt(r, cRight, d0);
    const f1 = ptAt(r + 1, cRight, d1);
    pushQuad(n0, n1, f1, f0);
    pushEdge(n0, n1);
    pushEdge(f0, f1);
  }

  // Unobstructed corner optical ribs only
  if (egoHits[0] === 0) pushEdge(ptAt(0, 0, nearD), ptAt(0, 0, coneDists[0]));
  if (egoHits[cRight] === 0) pushEdge(ptAt(0, cRight, nearD), ptAt(0, cRight, coneDists[cRight]));
  if (maxL > 0 && egoHits[maxL * cols] === 0) {
    pushEdge(ptAt(maxL, 0, nearD), ptAt(maxL, 0, coneDists[maxL * cols]));
  }
  if (maxR > 0 && egoHits[maxR * cols + cRight] === 0) {
    pushEdge(ptAt(maxR, cRight, nearD), ptAt(maxR, cRight, coneDists[maxR * cols + cRight]));
  }

  // Build 2D unobstructed ground footprint polygon & outline (strictly outside ego shadow!)
  const colNearPt = new Array(cols).fill(null);
  const colFarPt = new Array(cols).fill(null);
  let unobstructedGroundColumns = 0;

  for (let c = 0; c < cols; c += 1) {
    let minGroundDist = Infinity;
    let maxGroundDist = -Infinity;
    let bestNear = null;
    let bestFar = null;

    // Scan top->bottom: if a ray hits ego, discard; if a ray hits ground/sidewalk surface (<= 0.22 m), keep!
    for (let r = 0; r < rows; r += 1) {
      const h = hits[r * cols + c];
      if (h.hitEgo) continue;
      if (h.kind === 'ground' || (h.kind === 'street' && h.point[1] <= 0.22)) {
        if (h.dist < minGroundDist) {
          minGroundDist = h.dist;
          bestNear = [h.point[0], h.point[1] + 0.008, h.point[2]];
        }
        if (h.dist > maxGroundDist) {
          maxGroundDist = h.dist;
          bestFar = [h.point[0], h.point[1] + 0.008, h.point[2]];
        }
      }
    }

    if (bestNear) {
      for (let r = 0; r < rows; r += 1) {
        const h = hits[r * cols + c];
        if (h.hitStreet && h.point[1] > 0.22 && h.dist > minGroundDist && h.dist > maxGroundDist) {
          maxGroundDist = h.dist;
          bestFar = [h.point[0], 0.155, h.point[2]];
        }
      }
      if (bestFar && maxGroundDist > minGroundDist + 0.25) {
        colNearPt[c] = bestNear;
        colFarPt[c] = bestFar;
        unobstructedGroundColumns += 1;
      }
    }
  }

  const footTriPos = [];
  const footEdgePos = [];
  for (let c = 0; c < cols - 1; c += 1) {
    const n0 = colNearPt[c];
    const f0 = colFarPt[c];
    const n1 = colNearPt[c + 1];
    const f1 = colFarPt[c + 1];
    if (n0 && f0 && n1 && f1) {
      const jumpNear = Math.hypot(n0[0] - n1[0], n0[2] - n1[2]);
      const jumpFar = Math.hypot(f0[0] - f1[0], f0[2] - f1[2]);
      if (jumpNear > 2.0 || jumpFar > 2.5) continue;
      footTriPos.push(n0[0], n0[1], n0[2], f0[0], f0[1], f0[2], f1[0], f1[1], f1[2]);
      footTriPos.push(n0[0], n0[1], n0[2], f1[0], f1[1], f1[2], n1[0], n1[1], n1[2]);
      footEdgePos.push(n0[0], n0[1], n0[2], n1[0], n1[1], n1[2]);
      footEdgePos.push(f0[0], f0[1], f0[2], f1[0], f1[1], f1[2]);
      if (c === 0 || !colNearPt[c - 1]) {
        footEdgePos.push(n0[0], n0[1], n0[2], f0[0], f0[1], f0[2]);
      }
      if (c === cols - 2 || !colNearPt[c + 2]) {
        footEdgePos.push(n1[0], n1[1], n1[2], f1[0], f1[1], f1[2]);
      }
    }
  }

  return {
    wedgeTriPos: new Float32Array(wedgeTriPos),
    edgeSegPos: new Float32Array(edgeSegPos),
    footTriPos: new Float32Array(footTriPos),
    footEdgePos: new Float32Array(footEdgePos),
    diagnostics: {
      channel: spec.channel,
      totalRays: rows * cols,
      egoBlockedRays,
      streetBlockedRays,
      groundHitRays,
      unobstructedGroundColumns,
    },
  };
}
