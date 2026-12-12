import { OrthographicCamera, PerspectiveCamera, Raycaster, Vector3 } from "../vendor/three/three.module.js";

const DEG = Math.PI / 180;
const DEFAULT_AZIMUTH = 63 * DEG;
const DEFAULT_ELEVATION = 34 * DEG;
const DEFAULT_DISTANCE = 52;

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const presets = {
  perspective: [DEFAULT_AZIMUTH, DEFAULT_ELEVATION],
  top: [DEFAULT_AZIMUTH, 89.99 * DEG],
  front: [0, 9 * DEG],
  rear: [Math.PI, 9 * DEG],
  side: [-Math.PI / 2, 9 * DEG],
};

export class LidarNavigation {
  constructor(canvas, requestRender, onPick) {
    this.canvas = canvas;
    this.requestRender = requestRender;
    this.perspective = new PerspectiveCamera(24, 1, 0.15, 500);
    this.top = new OrthographicCamera(-1, 1, 1, -1, 0.15, 500);
    this.ego = new Vector3(0, 0, -1.3);
    this.target = this.ego.clone();
    this.orbitRay = new Raycaster();
    this.groundZ = -1.3;
    this.aspect = 1;
    this.freeOrbit = false;
    this.cancelListeners = new AbortController();
    const { signal } = this.cancelListeners;

    canvas.addEventListener("contextmenu", event => event.preventDefault(), { signal });
    canvas.addEventListener("pointerdown", event => {
      if (this.drag || ![0, 2].includes(event.button)) return;
      canvas.setPointerCapture(event.pointerId);
      this.drag = {
        id: event.pointerId, button: event.button, x: event.clientX, y: event.clientY,
        startX: event.clientX, startY: event.clientY, moved: false,
      };
    }, { signal });
    canvas.addEventListener("pointermove", event => this.move(event), { signal });
    canvas.addEventListener("pointerup", event => {
      if (this.drag?.id !== event.pointerId) return;
      const { button, moved } = this.drag;
      this.drag = null;
      if (button === 0 && !moved) onPick(event);
    }, { signal });
    canvas.addEventListener("lostpointercapture", () => { this.drag = null; }, { signal });
    canvas.addEventListener("pointercancel", () => { this.drag = null; }, { signal });
    canvas.addEventListener("wheel", event => {
      if (!event.deltaY) return;
      event.preventDefault();
      const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
      this.zoomGoal = clamp(this.zoomGoal * Math.exp(clamp(pixels, -260, 260) * 0.0015), 3.5, 150);
      this.requestRender();
    }, { signal, passive: false });
    this.reset();
  }

  move(event) {
    const drag = this.drag;
    if (!drag || drag.id !== event.pointerId) return;
    if (!drag.moved && Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) < 4) return;
    drag.moved = true;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (drag.button === 2) {
      this.followId = null;
      this.flight = null;
      const scale = 2 * this.distance * Math.tan(12 * DEG) / this.canvas.clientHeight;
      const sin = Math.sin(this.azimuth), cos = Math.cos(this.azimuth);
      const along = -dy * scale / Math.max(0.3, Math.sin(this.elevation));
      this.target.x += dx * scale * sin + along * cos;
      this.target.y += -dx * scale * cos + along * sin;
    } else {
      this.azimuth += dx * 0.21 * DEG;
      if (this.freeOrbit && this.preset !== "top") {
        this.elevation = clamp(this.elevation + dy * 0.16 * DEG, 7 * DEG, 85 * DEG);
      }
    }
    this.requestRender();
  }

  setEgo(lidarCalibration) {
    this.ego.set(0, 0, -1.3);
    if (lidarCalibration) this.ego.setFromMatrixPosition(lidarCalibration);
    this.groundZ = this.ego.z;
    if (!this.hasFrame) this.reset();
    this.hasFrame = true;
  }

  reset() {
    this.followId = null;
    this.flight = null;
    this.target.copy(this.ego);
    this.distance = this.zoomGoal = DEFAULT_DISTANCE;
    this.setPreset("perspective");
  }

  setPreset(preset) {
    if (!Object.hasOwn(presets, preset)) return;
    this.preset = preset;
    [this.azimuth, this.elevation] = presets[preset];
    this.requestRender();
  }

  rotate(degrees) {
    this.azimuth += degrees * DEG;
    this.requestRender();
  }

  focus(box, keepZoom = false) {
    this.followId = box.track_id;
    const end = new Vector3().fromArray(box.center_lidar_xyz);
    if (!keepZoom) this.zoomGoal = clamp(Math.max(...box.size_wlh) * 3, 5, 38);
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.flight = null;
      this.target.copy(end);
      this.distance = this.zoomGoal;
    } else {
      this.flight = { start: this.target.clone(), end, elapsed: 0, distance: this.distance };
    }
    this.requestRender();
  }

  update(dt) {
    const delta = this.zoomGoal - this.distance;
    const zooming = Math.abs(delta) > 0.01;
    if (this.flight) {
      const flight = this.flight;
      const t = Math.min(1, (flight.elapsed += dt) / 360);
      const progress = t * t * (3 - 2 * t);
      this.target.lerpVectors(flight.start, flight.end, progress);
      this.distance = flight.distance + (this.zoomGoal - flight.distance) * progress;
      if (t === 1) this.flight = null;
    } else {
      this.distance = zooming ? this.distance + delta * (1 - Math.exp(-dt / 46)) : this.zoomGoal;
    }
    const isTop = this.preset === "top";
    const camera = isTop ? this.top : this.perspective;
    const halfHeight = this.distance * Math.tan(12 * DEG);
    if (isTop) {
      camera.left = -halfHeight * this.aspect;
      camera.right = halfHeight * this.aspect;
      camera.bottom = -halfHeight;
      camera.top = halfHeight;
    } else {
      camera.aspect = this.aspect;
    }
    const distanceXY = this.distance * Math.cos(this.elevation);
    camera.up.set(0, 0, 1);
    camera.position.set(
      this.target.x + distanceXY * Math.cos(this.azimuth),
      this.target.y + distanceXY * Math.sin(this.azimuth),
      Math.max(this.groundZ + 0.5, this.target.z + this.distance * Math.sin(this.elevation)),
    );
    camera.lookAt(this.target);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    this.camera = camera;
    return zooming || !!this.flight;
  }

  dispose() {
    this.cancelListeners.abort();
  }
}
