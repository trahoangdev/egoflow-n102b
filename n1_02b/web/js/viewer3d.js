import { trackName } from "./state.js";
/* Display-only Three.js viewer in the original Z-up LIDAR_TOP coordinates. */
import * as THREE from "../vendor/three/three.module.js";
import { pose } from "./camera-projection.js";
import { LidarNavigation } from "./lidar-navigation.js";

const SOURCE_NAMES = {
  keyframe: "Mốc", interpolated: "Nội suy", propagated: "Ngoại suy", preview: "Preview", prelabel: "Gợi ý",
};

const TRACK_COLORS = [0x8ab6c7, 0xb8ab88, 0xb29ab9, 0xa5b897, 0x97aacc, 0xc4a390];
const CACHE_LIMIT = 5;

const vertexShader = `
  attribute vec3 lidarColor;
  uniform float pointSize;
  uniform vec3 selectedCenter;
  uniform mat3 boxRotationInverse;
  uniform vec3 boxHalfSize;
  uniform bool highlight;
  varying vec3 rgb;
  varying float heightM;
  varying float insideBox;
  void main() {
    rgb = lidarColor;
    heightM = position.z;
    vec3 local = boxRotationInverse * (position - selectedCenter);
    insideBox = highlight && all(lessThanEqual(abs(local), boxHalfSize)) ? 1.0 : 0.0;
    gl_PointSize = pointSize + insideBox * 0.85;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const fragmentShader = `
  uniform int colorMode;
  uniform float brightness;
  uniform float outsideScale;
  varying vec3 rgb;
  varying float heightM;
  varying float insideBox;
  void main() {
    vec3 color = rgb;
    if (colorMode == 1) {
      float height = clamp((heightM + 2.0) / 6.0, 0.0, 1.0);
      color = mix(vec3(0.43, 0.51, 0.63), vec3(0.97, 0.80, 0.52), height);
    } else if (colorMode == 2) {
      color = vec3(0.89, 0.90, 0.92);
    } else {
      float gray = (rgb.r + rgb.g + rgb.b) / 3.0;
      color = vec3(gray) + (rgb - vec3(gray)) * 1.45;
      color = rgb == vec3(1.0) ? vec3(0.96, 0.97, 0.98) : color * 1.22 - 0.012;
    }
    color = mix(color * brightness * outsideScale, vec3(1.0, 0.79, 0.37), insideBox);
    gl_FragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
  }
`;

export function trackColor(id) {
  let hash = 0;
  for (const c of id) hash = (Math.imul(hash, 31) + c.charCodeAt(0)) >>> 0;
  return TRACK_COLORS[hash % TRACK_COLORS.length];
}

export class Lidar3DViewer {
  constructor(mount, fallback, onSelect, status) {
    this.mountEl = mount;
    this.status = status;
    this.onSelect = onSelect;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x292b31);
    this.cache = new Map();
    this.boxes = new Map();
    this.job = 0;
    this.visible = true;
    this.mode = "overview";
    this.settings = { color: "rgb", size: 1.5, brightness: 1, freeOrbit: false, dim: false };
    this.labels = document.createElement("div");
    this.labels.className = "lidar-labels";
    this.labels.setAttribute("aria-hidden", "true");

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    } catch (_error) {
      fallback.hidden = false;
      return;
    }
    fallback.hidden = true;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    const canvas = this.renderer.domElement;
    canvas.setAttribute("aria-label", "Đám mây điểm LiDAR. Kéo ngang để xoay, chuột phải để dịch, cuộn để thu phóng.");
    mount.append(canvas, this.labels);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.navigation = new LidarNavigation(canvas, () => this.requestRender(), event => this.pick(event));
    canvas.addEventListener("dblclick", event => {
      if (this.tool === "select") this.pick(event, true);
    });
    this.resizeObserver.observe(mount);
    this.setupGeometry();
    this.resize();
  }

  setupGeometry() {
    this.cloudGeometry = new THREE.BufferGeometry();
    this.cloudGeometry.setDrawRange(0, 0);
    this.pointMaterial = new THREE.ShaderMaterial({
      uniforms: {
        pointSize: { value: 1.5 * this.renderer.getPixelRatio() },
        brightness: { value: 1 },
        colorMode: { value: 0 },
        highlight: { value: false },
        outsideScale: { value: 1 },
        selectedCenter: { value: new THREE.Vector3() },
        boxRotationInverse: { value: new THREE.Matrix3() },
        boxHalfSize: { value: new THREE.Vector3() },
      },
      vertexShader,
      fragmentShader,
      toneMapped: false,
    });
    this.allocate(1);
    this.cloud = new THREE.Points(this.cloudGeometry, this.pointMaterial);
    this.cloud.frustumCulled = false;
    this.scene.add(this.cloud);
    this.boxGroup = new THREE.Group();
    this.scene.add(this.boxGroup);
    const cube = new THREE.BoxGeometry(1, 1, 1);
    this.edges = new THREE.EdgesGeometry(cube);
    cube.dispose();
    new THREE.LineSegments(this.edges).computeLineDistances();
    this.bounds = new THREE.Box3(new THREE.Vector3(-0.5, -0.5, -0.5), new THREE.Vector3(0.5, 0.5, 0.5));
  }

  allocate(capacity) {
    // Allocate by sweep capacity. Replacing attributes also releases the old
    // GPU buffers, while normal frame changes update the same allocation.
    if (this.capacity) this.cloudGeometry.dispose();
    this.capacity = capacity;
    const position = new THREE.BufferAttribute(new Float32Array(capacity * 3), 3);
    const color = new THREE.BufferAttribute(new Uint8Array(capacity * 3), 3, true);
    this.cloudGeometry.setAttribute("position", position.setUsage(THREE.DynamicDrawUsage));
    this.cloudGeometry.setAttribute("lidarColor", color.setUsage(THREE.DynamicDrawUsage));
  }

  resize() {
    if (!this.navigation || this.disposed) return;
    const { clientWidth: width, clientHeight: height } = this.mountEl;
    if (!width || !height) return;
    this.navigation.aspect = width / height;
    this.renderer.setSize(width, height, false);
    this.requestRender();
  }

  setVisible(visible) {
    this.visible = visible;
    if (visible) this.resize();
  }

  resetScene() {
    if (this.navigation) {
      this.navigation.hasFrame = false;
      this.navigation.setEgo(null);
      this.navigation.hasFrame = false;
    }
    this.clearFrame();
    this.cache.clear();
  }

  clearFrame() {
    this.frameKey = null;
    this.lastPick = null;
    this.job += 1;
    this.worker?.postMessage({ type: "cancel" });
    this.cloudGeometry?.setDrawRange(0, 0);
    if (!this.navigation) return;
    this.setBoxes([], null);
    this.setStatus("idle", 0, []);
  }

  setFrameData({ points, boxes = [], selectedTrackId, sceneToken, frame }) {
    if (!this.navigation || this.disposed) return;
    if (!frame || !points) return this.clearFrame();
    const key = `${sceneToken}/${frame.frame_index}/${frame.sample_token}`;
    if (key !== this.frameKey) {
      this.frameKey = key;
      const [lidar] = frame.lidar_transforms || [];
      this.navigation.setEgo(lidar ? pose(lidar.translation, lidar.rotation).invert() : null);
      const cached = this.cache.get(key);
      if (cached) {
        this.cache.delete(key);
        this.cache.set(key, cached);
        this.upload(cached.positions, cached.colors);
        this.setStatus(cached.coverage ? "ready" : "fallback", cached.coverage, cached.usedChannels);
      } else {
        const positions = new Float32Array(points.length * 3);
        points.forEach((point, index) => positions.set(point, index * 3));
        this.upload(positions);
        this.setStatus(positions.length ? "loading" : "empty", 0, []);
        if (frame.sensor_available !== false) this.requestColors({ sceneToken, frame, initialPositions: positions });
      }
    }
    this.setBoxes(boxes, selectedTrackId);
    const nav = this.navigation;
    if (nav.followId != null) {
      if (!this.selectedBox || selectedTrackId !== nav.followId) {
        nav.followId = null;
        nav.flight = null;
      } else if (this.followFrame !== key) {
        nav.focus(this.selectedBox, true);
      }
    }
    this.followFrame = key;
  }

  requestColors(data) {
    const job = ++this.job;
    try {
      if (!this.worker) {
        this.worker = new Worker(new URL("./lidar-color-worker.js", import.meta.url), { type: "module" });
        this.worker.onmessage = ({ data: result }) => {
          if (result.job !== this.job || !this.frameKey || this.disposed) return;
          if (result.failed) {
            this.setStatus("fallback", 0, []);
            return;
          }
          if (result.complete) {
            this.cache.set(this.frameKey, result);
            if (this.cache.size > CACHE_LIMIT) this.cache.delete(this.cache.keys().next().value);
          }
          this.upload(result.positions, result.colors);
          this.setStatus(result.coverage ? "ready" : "fallback", result.coverage, result.usedChannels);
        };
        this.worker.onerror = () => {
          this.worker?.terminate();
          this.worker = null;
          if (this.frameKey) this.setStatus("fallback", 0, []);
        };
      }
      this.worker.postMessage({ ...data, job }, [data.initialPositions.buffer]);
    } catch (_error) {
      this.setStatus("fallback", 0, []);
    }
  }

  upload(positions, colors) {
    const count = positions.length / 3;
    if (count > this.capacity) this.allocate(2 ** Math.ceil(Math.log2(count)));
    const xyz = this.cloudGeometry.getAttribute("position");
    if (xyz.array !== positions) {
      xyz.array.set(positions);
      xyz.needsUpdate = true;
    }
    const rgb = this.cloudGeometry.getAttribute("lidarColor");
    if (colors) rgb.array.set(colors);
    else rgb.array.fill(255, 0, positions.length);
    rgb.needsUpdate = true;
    this.cloudGeometry.setDrawRange(0, count);
    this.requestRender();
  }

  setStatus(state, count, channels) {
    this.rgbStatus = { state, count, channels };
    this.renderStatus();
  }

  renderStatus() {
    if (!this.rgbStatus || !this.status) return;
    const { state, count, channels } = this.rgbStatus;
    const total = this.cloudGeometry.drawRange.count;
    const format = new Intl.NumberFormat("vi-VN");
    const pointLabel = `${format.format(total)} điểm`;
    let message = pointLabel;
    if (state === "idle") message = "";
    else if (state === "empty") message = "Thiếu dữ liệu LiDAR";
    else if (this.settings.color === "rgb") {
      if (state === "loading") message = `${pointLabel} · Đang lấy màu RGB…`;
      else if (state === "fallback") message = `${pointLabel} · Thiếu RGB, dùng trắng`;
      else message = `${format.format(count)} / ${pointLabel} RGB · ${channels.length}/6 camera`;
    }
    this.status.value = message;
    this.status.title = channels.join(", ");
    Object.assign(this.status.dataset, {
      rgbState: state, frameKey: this.frameKey || "", pointCount: total, rgbCount: count, cameraCount: channels.length,
    });
  }

  setDisplay(mode, overviewBoxes) {
    this.mode = mode;
    this.overviewBoxes = overviewBoxes;
    this.refreshBoxes();
  }

  configure(settings) {
    Object.assign(this.settings, settings);
    if (!this.navigation) return;
    this.navigation.freeOrbit = this.settings.freeOrbit;
    this.pointMaterial.uniforms.pointSize.value = this.settings.size * this.renderer.getPixelRatio();
    this.pointMaterial.uniforms.brightness.value = this.settings.brightness;
    this.pointMaterial.uniforms.colorMode.value = { rgb: 0, height: 1, mono: 2 }[this.settings.color];
    this.renderStatus();
    this.refreshBoxes();
  }

  setBoxes(boxes, selectedTrackId) {
    this.selected = selectedTrackId;
    const incoming = new Set();
    this.selectedBox = null;
    for (const box of boxes) {
      if (box.track_id === selectedTrackId) this.selectedBox = box;
      incoming.add(box.track_id);
      let item = this.boxes.get(box.track_id);
      if (!item) {
        const material = new THREE.LineDashedMaterial({ transparent: true, depthWrite: false });
        const object = new THREE.LineSegments(this.edges, material);
        const label = document.createElement("span");
        this.labels.appendChild(label);
        this.boxGroup.add(object);
        item = { object, material, label };
        this.boxes.set(box.track_id, item);
      }
      const { object, label } = item;
      object.position.fromArray(box.center_lidar_xyz);
      const [w, l, h] = box.size_wlh;
      object.scale.set(l, w, h);
      const [qw, qx, qy, qz] = box.rotation_lidar_wxyz;
      object.quaternion.set(qx, qy, qz, qw).normalize();
      item.source = box.source;
      label.dataset.source = box.source;
      label.dataset.track = box.track_id;
      label.title = box.track_id;
      label.textContent = `${trackName(box)} · ${SOURCE_NAMES[box.source] || box.source}`;
    }
    for (const [trackId, item] of this.boxes) {
      if (incoming.has(trackId)) continue;
      this.boxGroup.remove(item.object);
      item.material.dispose();
      item.label.remove();
      this.boxes.delete(trackId);
    }
    this.refreshBoxes();
  }

  refreshBoxes() {
    if (!this.pointMaterial) return;
    const annotating = this.mode === "annotation";
    this.boxGroup.visible = annotating || this.overviewBoxes;
    for (const [trackId, item] of this.boxes) {
      const selected = trackId === this.selected;
      const { material, object, label, source } = item;
      label.dataset.selected = String(selected);
      material.color.setHex(selected ? 0xffd684 : trackColor(trackId));
      material.opacity = selected ? 1 : annotating ? (source === "keyframe" ? 0.82 : 0.68) : 0.43;
      material.dashSize = source === "preview" ? 0.16 : source === "propagated" ? 0.42 : 1;
      material.gapSize = source === "preview" ? 0.10 : source === "propagated" ? 0.08 : 0;
      object.renderOrder = selected ? 2 : 1;
    }
    const selected = this.selectedBox;
    const uniforms = this.pointMaterial.uniforms;
    uniforms.highlight.value = annotating && Boolean(selected);
    uniforms.outsideScale.value = annotating && selected && this.settings.dim ? 0.44 : 1;
    if (selected) {
      const [w, l, h] = selected.size_wlh;
      uniforms.selectedCenter.value.fromArray(selected.center_lidar_xyz);
      uniforms.boxHalfSize.value.set(l / 2, w / 2, h / 2);
      const rotation = pose(selected.center_lidar_xyz, selected.rotation_lidar_wxyz);
      uniforms.boxRotationInverse.value.setFromMatrix4(rotation).transpose();
    }
    this.labels.hidden = !annotating;
    this.requestRender();
  }

  placeLabels(camera) {
    if (this.labels.hidden) return;
    const { clientWidth: width, clientHeight: height } = this.mountEl;
    const projected = new THREE.Vector3();
    const placed = [];
    const place = item => {
      const { object, label } = item;
      projected.set(0, 0, 0.5);
      object.localToWorld(projected);
      projected.project(camera);
      const x = (projected.x + 1) * width * 0.5;
      const y = (1 - projected.y) * height * 0.5;
      const w = Math.min(160, label.textContent.length * 5.6);
      const collision = placed.some(p => Math.abs(y - p.y) < 20 && Math.abs(x - p.x) < (w + p.w) * 0.5);
      label.hidden = projected.z < -1 || projected.z > 1 || x < w / 2 || x > width - w / 2 ||
        y < 22 || y > height - 26 || collision || placed.length >= 18;
      if (label.hidden) return;
      placed.push({ x, y, w });
      label.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px) translate(-50%, -100%)`;
    };
    const selected = this.boxes.get(this.selected);
    if (selected) place(selected);
    for (const item of this.boxes.values()) if (item !== selected) place(item);
  }

  zoom(factor) {
    if (!this.navigation) return;
    this.navigation.zoomGoal = Math.max(3.5, Math.min(150, this.navigation.zoomGoal / factor));
    this.requestRender();
  }

  setTool(tool, dimensions, onDraw, onPin) {
    if (!this.renderer) return;
    this.toolEvents?.abort();
    this.toolEvents = new AbortController();
    const { signal } = this.toolEvents;
    const canvas = this.renderer.domElement;
    this.tool = tool;
    canvas.style.cursor = tool === "select" ? "" : "crosshair";
    if (tool === "select") return;
    const ray = new THREE.Raycaster();
    const ground = new THREE.Plane(new THREE.Vector3(0,0,1));
    const project = event => {
      const r = canvas.getBoundingClientRect();
      ray.setFromCamera({
        x: 2*(event.clientX-r.left)/r.width-1, y: 1-2*(event.clientY-r.top)/r.height,
      }, this.navigation.camera);
      ground.constant = -this.navigation.groundZ;
      const point = ray.ray.intersectPlane(ground, new THREE.Vector3());
      return point && point.length() < 120 ? point : null;
    };
    let start, ghost;
    const clear = () => {
      start = null;
      if (ghost) {
        this.scene.remove(ghost);
        ghost.material.dispose();
        ghost = null;
        this.requestRender();
      }
    };
    signal.addEventListener("abort", clear);
    canvas.addEventListener("pointerdown", e => {
      if (e.button !== 0 || !e.isPrimary || !this.frameKey) return;
      e.stopImmediatePropagation();
      const point = project(e);
      if (!point) return;
      if (tool === "pin") return onPin(point.x, point.y);
      canvas.setPointerCapture(e.pointerId);
      start = {point, frame: this.frameKey, id:e.pointerId};
      ghost = new THREE.LineSegments(this.edges, new THREE.LineBasicMaterial({color:0x55e3ef,depthTest:false}));
      ghost.visible = false;
      this.scene.add(ghost);
    }, {capture:true,signal});
    const preview = e => {
      if (!start || start.id !== e.pointerId || start.frame !== this.frameKey) return;
      const end = project(e);
      const length = end?.distanceTo(start.point);
      ghost.visible = !!end && length >= 0.15 && length <= 40;
      this.requestRender();
      if (!ghost.visible) return;
      const [w,,h] = dimensions();
      ghost.position.lerpVectors(start.point,end,0.5);
      ghost.position.z += h/2;
      ghost.scale.set(length,w,h);
      const yaw = Math.atan2(end.y-start.point.y,end.x-start.point.x);
      ghost.rotation.z = yaw;
      return {center_lidar_xyz:ghost.position.toArray(), size_wlh:[w,length,h],
        yaw_lidar_deg:yaw*180/Math.PI, rotation_lidar_wxyz:[Math.cos(yaw/2),0,0,Math.sin(yaw/2)]};
    };
    canvas.addEventListener("pointermove",preview,{signal});
    canvas.addEventListener("pointerup", e => {
      if (start?.id !== e.pointerId) return;
      const geometry = preview(e);
      clear();
      if (geometry) onDraw(geometry);
    },{signal});
    canvas.addEventListener("lostpointercapture",clear,{signal});
  }

  placementView(box) {
    if (!this.navigation) return;
    const nav = this.navigation;
    nav.reset();
    nav.setPreset("top");
    nav.target.lerp(new THREE.Vector3(...box.center_lidar_xyz),.5);
    nav.distance = nav.zoomGoal = Math.max(95, (Math.hypot(...box.center_lidar_xyz)/2+10)/Math.tan(12*Math.PI/180));
    nav.update(0);
    this.requestRender();
  }

  focusPoint(event) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const xyz = this.cloudGeometry.getAttribute("position");
    const p = new THREE.Vector3();
    let best = 12, index = -1;
    for (let i=0; i<this.cloudGeometry.drawRange.count; i++) {
      p.fromBufferAttribute(xyz,i).project(this.navigation.camera);
      if (Math.abs(p.z) > 1) continue;
      const d = Math.hypot((1+p.x)*r.width/2+r.left-event.clientX,(1-p.y)*r.height/2+r.top-event.clientY);
      if (d < best) { best = d; index = i; }
    }
    if (index >= 0) this.focus({track_id:null,center_lidar_xyz:p.fromBufferAttribute(xyz,index).toArray(),size_wlh:[4,4,4]});
  }

  pick(event, twice = false) {
    if (!this.navigation.camera) return;
    if (!this.boxGroup.visible) return twice && this.focusPoint(event);
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ray = this.navigation.orbitRay;
    ray.setFromCamera({
      x: 2 * (event.clientX - rect.left) / rect.width - 1,
      y: 1 - 2 * (event.clientY - rect.top) / rect.height,
    }, this.navigation.camera);
    let nearest = Infinity, selected;
    const local = new THREE.Ray();
    const inverse = new THREE.Matrix4();
    const point = new THREE.Vector3();
    for (const [trackId, { object }] of this.boxes) {
      object.updateWorldMatrix(true, false);
      inverse.copy(object.matrixWorld).invert();
      local.copy(ray.ray).applyMatrix4(inverse);
      const hit = local.intersectBox(this.bounds, point);
      if (!hit) continue;
      const distance = ray.ray.origin.distanceTo(hit.applyMatrix4(object.matrixWorld));
      if (distance >= nearest) continue;
      nearest = distance;
      selected = trackId;
    }
    if (selected == null) return twice && this.focusPoint(event);
    this.onSelect?.(selected, twice);
  }

  setPreset(preset) { this.navigation?.setPreset(preset); }
  reset() { this.navigation?.reset(); }
  focus(box) { this.navigation?.focus(box); }
  rotate(degrees) { this.navigation?.rotate(degrees); }

  requestRender() {
    if (this.rafId || this.disposed || !this.visible || !this.navigation) return;
    this.rafId = requestAnimationFrame(now => {
      this.rafId = 0;
      if (this.disposed || !this.visible || !this.mountEl.clientWidth) return;
      const dt = Math.min(40, now - (this.lastRender ?? now - 16));
      this.lastRender = now;
      const zooming = this.navigation.update(dt);
      this.renderer.render(this.scene, this.navigation.camera);
      this.placeLabels(this.navigation.camera);
      if (zooming) this.requestRender();
    });
  }

  dispose() {
    this.toolEvents?.abort();
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver?.disconnect();
    this.navigation?.dispose();
    this.worker?.terminate();
    this.cache.clear();
    for (const item of this.boxes.values()) item.material.dispose();
    this.boxes.clear();
    this.edges?.dispose();
    this.cloudGeometry?.dispose();
    this.pointMaterial?.dispose();
    this.renderer?.dispose();
    this.renderer?.forceContextLoss();
    this.renderer?.domElement.remove();
    this.labels.remove();
  }
}
