/* High-DPI 2D Bird's-Eye-View LiDAR Canvas Renderer & Interactive Box Editor.
 *
 * Conventions:
 * - LIDAR_TOP XY in meters: +X right, +Y up.
 * - size_wlh = [width, length, height]: length along local +X heading (yaw_lidar_deg), width along +Y.
 */

import { getClassColor, getClassDefaultSize } from "./state.js";

const RANGE_RINGS_M = [10, 20, 30, 40, 50];
const DEFAULT_PX_PER_M = 11.0;
const MIN_PX_PER_M = 2.5;
const MAX_PX_PER_M = 85.0;

function degToRad(deg) {
  return (deg * Math.PI) / 180.0;
}

function radToDeg(rad) {
  return (rad * 180.0) / Math.PI;
}

function normalizeDeg(deg) {
  let d = deg % 360;
  if (d > 180) d -= 360;
  if (d <= -180) d += 360;
  return d;
}

function pointInBox(px, py, box, pad = 0.25) {
  const cx = box.center_lidar_xyz[0];
  const cy = box.center_lidar_xyz[1];
  const hw = 0.5 * box.size_wlh[0] + pad;
  const hl = 0.5 * box.size_wlh[1] + pad;
  const yaw = degToRad(box.yaw_lidar_deg);
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const dx = px - cx;
  const dy = py - cy;
  const lx = dx * cosY + dy * sinY;
  const ly = -dx * sinY + dy * cosY;
  return Math.abs(lx) <= hl && Math.abs(ly) <= hw;
}

export class BevViewport {
  constructor(canvas, hudEl, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.hudEl = hudEl;
    this.callbacks = callbacks;

    this.centerX = 12.0;
    this.centerY = 0.0;
    this.scale = DEFAULT_PX_PER_M;
    this.cssWidth = 640;
    this.cssHeight = 480;
    this.dpr = 1;

    this.points = [];
    this.boxes = [];
    this.trajectories = {};
    this.issues = [];
    this.selectedTrackId = null;
    this.tool = "select"; // 'select' | 'draw' | 'pin'
    this.editable = true;
    this.drawClass = "car";

    this._drag = null;
    this._hoverWorld = null;
    this._rafPending = false;

    this._resizeObs = new ResizeObserver(() => this._resize());
    if (canvas.parentElement) {
      this._resizeObs.observe(canvas.parentElement);
    }
    this._bindEvents();
    this._resize();
  }

  destroy() {
    this._resizeObs.disconnect();
  }

  setTool(tool) {
    this.tool = tool;
    this.canvas.style.cursor = tool === "select" ? "grab" : "crosshair";
  }

  setEditable(editable) {
    this.editable = Boolean(editable);
  }

  setDrawClass(className) {
    this.drawClass = className || "car";
  }

  setData({ points = [], boxes = [], trajectories = {}, issues = [], selectedTrackId = null }) {
    this.points = points;
    this.boxes = boxes.map((b) => ({
      ...b,
      center_lidar_xyz: [...b.center_lidar_xyz],
      size_wlh: [...b.size_wlh],
    }));
    this.trajectories = trajectories;
    this.issues = issues;
    this.selectedTrackId = selectedTrackId;
    this.requestRender();
  }

  setSelectedTrack(trackId) {
    this.selectedTrackId = trackId;
    this.requestRender();
  }

  resetCamera() {
    this.centerX = 12.0;
    this.centerY = 0.0;
    this.scale = DEFAULT_PX_PER_M;
    this.requestRender();
  }

  focusBox(box) {
    if (!box) return;
    this.centerX = box.center_lidar_xyz[0];
    this.centerY = box.center_lidar_xyz[1];
    this.scale = Math.max(this.scale, 18.0);
    this.requestRender();
  }

  _resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const rect = parent.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.cssWidth = rect.width;
    this.cssHeight = rect.height;
    this.canvas.width = Math.round(rect.width * this.dpr);
    this.canvas.height = Math.round(rect.height * this.dpr);
    this.requestRender();
  }

  worldToScreen(wx, wy) {
    const sx = 0.5 * this.cssWidth + (wx - this.centerX) * this.scale;
    const sy = 0.5 * this.cssHeight - (wy - this.centerY) * this.scale;
    return [sx, sy];
  }

  screenToWorld(sx, sy) {
    const wx = this.centerX + (sx - 0.5 * this.cssWidth) / this.scale;
    const wy = this.centerY - (sy - 0.5 * this.cssHeight) / this.scale;
    return [wx, wy];
  }

  _getHandleHit(sx, sy, box) {
    if (!box) return null;
    const cx = box.center_lidar_xyz[0];
    const cy = box.center_lidar_xyz[1];
    const w = box.size_wlh[0];
    const l = box.size_wlh[1];
    const yaw = degToRad(box.yaw_lidar_deg);
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);

    // Front rotation handle (+0.5*l + 1.1m ahead)
    const rotDist = 0.5 * l + Math.max(0.8, 12 / this.scale);
    const [rx, ry] = this.worldToScreen(cx + rotDist * cosY, cy + rotDist * sinY);
    if (Math.hypot(sx - rx, sy - ry) <= 10) return "rotate";

    // Side width handle (+0.5*w)
    const [wxS, wyS] = this.worldToScreen(cx - 0.5 * w * sinY, cy + 0.5 * w * cosY);
    if (Math.hypot(sx - wxS, sy - wyS) <= 9) return "resize_w";

    // Rear length handle (-0.5*l)
    const [lxS, lyS] = this.worldToScreen(cx - 0.5 * l * cosY, cy - 0.5 * l * sinY);
    if (Math.hypot(sx - lxS, sy - lyS) <= 9) return "resize_l";

    return null;
  }

  _bindEvents() {
    const canvas = this.canvas;
    const getPos = (ev) => {
      const r = canvas.getBoundingClientRect();
      return [ev.clientX - r.left, ev.clientY - r.top];
    };

    canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      canvas.setPointerCapture(ev.pointerId);
      const [sx, sy] = getPos(ev);
      const [wx, wy] = this.screenToWorld(sx, sy);

      if (this.tool === "pin") {
        this.callbacks.onPinIssue?.(wx, wy);
        return;
      }

      if (this.tool === "draw" && this.editable) {
        this._drag = {
          kind: "draw",
          startX: wx,
          startY: wy,
          currX: wx,
          currY: wy,
        };
        this.requestRender();
        return;
      }

      const selectedBox = this.boxes.find((b) => b.track_id === this.selectedTrackId);
      if (this.editable && selectedBox) {
        const handle = this._getHandleHit(sx, sy, selectedBox);
        if (handle) {
          this._drag = {
            kind: handle,
            box: selectedBox,
            origCenter: [...selectedBox.center_lidar_xyz],
            origSize: [...selectedBox.size_wlh],
            origYaw: selectedBox.yaw_lidar_deg,
          };
          return;
        }
      }

      // Hit test boxes (prefer selected or smallest area)
      const hits = this.boxes.filter((b) => pointInBox(wx, wy, b, 0.2));
      if (hits.length > 0) {
        hits.sort((a, b) => a.size_wlh[0] * a.size_wlh[1] - b.size_wlh[0] * b.size_wlh[1]);
        const target = hits[0];
        if (this.callbacks.onSelectBox?.(target) === false) return;
        this.selectedTrackId = target.track_id;
        if (this.editable) {
          const box = this.boxes.find((b) => b.track_id === target.track_id) || target;
          this._drag = {
            kind: "move",
            box,
            offsetX: wx - target.center_lidar_xyz[0],
            offsetY: wy - target.center_lidar_xyz[1],
            moved: false,
          };
        }
        this.requestRender();
        return;
      }

      // Click empty space -> pan (or deselect if minimal drag)
      this._drag = {
        kind: "pan",
        startSx: sx,
        startSy: sy,
        origCenterX: this.centerX,
        origCenterY: this.centerY,
        moved: false,
      };
    });

    canvas.addEventListener("pointermove", (ev) => {
      const [sx, sy] = getPos(ev);
      const [wx, wy] = this.screenToWorld(sx, sy);
      this._hoverWorld = [wx, wy];

      if (!this._drag) {
        this._updateHud();
        return;
      }

      const d = this._drag;
      if (d.kind === "pan") {
        const dx = sx - d.startSx;
        const dy = sy - d.startSy;
        if (Math.hypot(dx, dy) > 3) d.moved = true;
        this.centerX = d.origCenterX - dx / this.scale;
        this.centerY = d.origCenterY + dy / this.scale;
      } else if (d.kind === "move") {
        d.moved = true;
        d.box.center_lidar_xyz[0] = wx - d.offsetX;
        d.box.center_lidar_xyz[1] = wy - d.offsetY;
        this.callbacks.onLiveEdit?.(d.box);
      } else if (d.kind === "rotate") {
        const dx = wx - d.box.center_lidar_xyz[0];
        const dy = wy - d.box.center_lidar_xyz[1];
        d.box.yaw_lidar_deg = normalizeDeg(radToDeg(Math.atan2(dy, dx)));
        this.callbacks.onLiveEdit?.(d.box);
      } else if (d.kind === "resize_w") {
        const yaw = degToRad(d.box.yaw_lidar_deg);
        const dx = wx - d.box.center_lidar_xyz[0];
        const dy = wy - d.box.center_lidar_xyz[1];
        const lat = Math.abs(-dx * Math.sin(yaw) + dy * Math.cos(yaw));
        d.box.size_wlh[0] = Math.max(0.25, Math.min(20.0, 2.0 * lat));
        this.callbacks.onLiveEdit?.(d.box);
      } else if (d.kind === "resize_l") {
        const yaw = degToRad(d.box.yaw_lidar_deg);
        const dx = wx - d.box.center_lidar_xyz[0];
        const dy = wy - d.box.center_lidar_xyz[1];
        const lon = Math.abs(dx * Math.cos(yaw) + dy * Math.sin(yaw));
        d.box.size_wlh[1] = Math.max(0.25, Math.min(30.0, 2.0 * lon));
        this.callbacks.onLiveEdit?.(d.box);
      } else if (d.kind === "draw") {
        d.currX = wx;
        d.currY = wy;
      }
      this._updateHud();
      this.requestRender();
    });

    canvas.addEventListener("pointerup", (ev) => {
      if (!this._drag) return;
      const d = this._drag;
      this._drag = null;

      if (d.kind === "pan") {
        if (!d.moved) {
          if (this.callbacks.onSelectBox?.(null) !== false) this.selectedTrackId = null;
          this.requestRender();
        }
        return;
      }

      if (d.kind === "draw") {
        const dx = d.currX - d.startX;
        const dy = d.currY - d.startY;
        const dist = Math.hypot(dx, dy);
        const defSize = getClassDefaultSize(this.drawClass);
        let cx = d.startX;
        let cy = d.startY;
        let yawDeg = 0.0;
        let length = defSize[1];
        if (dist >= 0.6) {
          cx = 0.5 * (d.startX + d.currX);
          cy = 0.5 * (d.startY + d.currY);
          yawDeg = normalizeDeg(radToDeg(Math.atan2(dy, dx)));
          length = Math.max(0.4, Math.min(25.0, dist));
        }
        this.callbacks.onDrawBox?.({
          center_xyz: [cx, cy, 0.5 * defSize[2] - 1.84],
          size_wlh: [defSize[0], length, defSize[2]],
          yaw_deg: yawDeg,
          class_name: this.drawClass,
        });
        this.requestRender();
        return;
      }

      if (d.kind === "move" && !d.moved) {
        return;
      }
      this.callbacks.onCommitBox?.(d.box);
    });

    canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const [sx, sy] = getPos(ev);
        const [wxBefore, wyBefore] = this.screenToWorld(sx, sy);
        const factor = ev.deltaY < 0 ? 1.14 : 1 / 1.14;
        const nextScale = Math.max(MIN_PX_PER_M, Math.min(MAX_PX_PER_M, this.scale * factor));
        this.scale = nextScale;
        const [wxAfter, wyAfter] = this.screenToWorld(sx, sy);
        this.centerX += wxBefore - wxAfter;
        this.centerY += wyBefore - wyAfter;
        this._updateHud();
        this.requestRender();
      },
      { passive: false },
    );
  }

  _updateHud() {
    if (!this.hudEl) return;
    const zoomPct = Math.round((this.scale / DEFAULT_PX_PER_M) * 100);
    if (this._hoverWorld) {
      this.hudEl.textContent = `X ${this._hoverWorld[0].toFixed(1)}m  Y ${this._hoverWorld[1].toFixed(1)}m  |  ${zoomPct}%  |  ${this.points.length} pts`;
    } else {
      this.hudEl.textContent = `${zoomPct}%  |  ${this.points.length} pts`;
    }
  }

  requestRender() {
    if (this._rafPending) return;
    this._rafPending = true;
    window.requestAnimationFrame(() => {
      this._rafPending = false;
      this.render();
    });
  }

  render() {
    const ctx = this.ctx;
    if (!ctx) return;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    ctx.fillStyle = "#080c12";
    ctx.fillRect(0, 0, this.cssWidth, this.cssHeight);

    const [egoX, egoY] = this.worldToScreen(0, 0);

    // Range rings
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (const r of RANGE_RINGS_M) {
      ctx.beginPath();
      ctx.arc(egoX, egoY, r * this.scale, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Ego axes
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.beginPath();
    ctx.moveTo(egoX - 18, egoY);
    ctx.lineTo(egoX + 26, egoY);
    ctx.moveTo(egoX, egoY - 14);
    ctx.lineTo(egoX, egoY + 14);
    ctx.stroke();

    // Ego vehicle footprint (~2.0m x 4.5m)
    const ew = 1.9 * this.scale;
    const el = 4.5 * this.scale;
    ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
    ctx.strokeStyle = "rgba(34, 211, 238, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.fillRect(egoX - 0.5 * el, egoY - 0.5 * ew, el, ew);
    ctx.strokeRect(egoX - 0.5 * el, egoY - 0.5 * ew, el, ew);

    // LiDAR points colored by elevation Z
    for (let i = 0; i < this.points.length; i += 1) {
      const pt = this.points[i];
      const [sx, sy] = this.worldToScreen(pt[0], pt[1]);
      if (sx < -2 || sy < -2 || sx > this.cssWidth + 2 || sy > this.cssHeight + 2) continue;
      const z = pt[2];
      if (z < -1.4) {
        ctx.fillStyle = "rgba(100, 116, 139, 0.45)";
      } else if (z < 0.2) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.75)";
      } else {
        ctx.fillStyle = "rgba(250, 204, 21, 0.85)";
      }
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }

    // Selected track trajectory polyline
    if (this.selectedTrackId && this.trajectories[this.selectedTrackId]) {
      const pts = this.trajectories[this.selectedTrackId];
      if (pts.length >= 2) {
        ctx.save();
        ctx.strokeStyle = "rgba(34, 211, 238, 0.75)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const [tx, ty] = this.worldToScreen(p.x_lidar, p.y_lidar);
          if (idx === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        });
        ctx.stroke();
        for (const p of pts) {
          const [tx, ty] = this.worldToScreen(p.x_lidar, p.y_lidar);
          ctx.fillStyle = p.source === "keyframe" ? "#22d3ee" : "#94a3b8";
          ctx.beginPath();
          ctx.arc(tx, ty, p.source === "keyframe" ? 3.5 : 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    const openIssueTrackIds = new Set(
      this.issues.filter((i) => i.status === "open" && i.track_id).map((i) => i.track_id),
    );

    // Oriented bounding boxes
    for (const box of this.boxes) {
      const isSelected = box.track_id === this.selectedTrackId;
      const color = getClassColor(box.nuscenes_category || box.class_name);
      const [cx, cy] = this.worldToScreen(box.center_lidar_xyz[0], box.center_lidar_xyz[1]);
      const wPx = box.size_wlh[0] * this.scale;
      const lPx = box.size_wlh[1] * this.scale;
      const yaw = degToRad(box.yaw_lidar_deg);
      const rs = box.review_state || (box.source === "keyframe" ? "confirmed" : "unreviewed_draft");

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-yaw); // Canvas Y points down

      if (box.source === "preview") {
        ctx.setLineDash([7, 4]);
      } else if (rs === "needs_categorization" || box.needs_categorization) {
        ctx.setLineDash([3, 3]);
      } else if (rs === "reviewed_accepted") {
        ctx.setLineDash([]);
      } else if (box.source === "interpolated" || box.source === "propagated") {
        ctx.setLineDash([6, 4]);
      } else if (box.source === "prelabel") {
        ctx.setLineDash([2, 3]);
      }

      ctx.fillStyle = isSelected
        ? "rgba(255, 255, 255, 0.14)"
        : rs === "needs_categorization"
          ? "rgba(232, 121, 249, 0.16)"
          : "rgba(15, 23, 42, 0.35)";
      ctx.strokeStyle = isSelected ? "#ffffff" : rs === "needs_categorization" ? "#e879f9" : color;
      ctx.lineWidth = isSelected ? 2.4 : rs === "confirmed" ? 2.0 : 1.7;
      ctx.fillRect(-0.5 * lPx, -0.5 * wPx, lPx, wPx);
      ctx.strokeRect(-0.5 * lPx, -0.5 * wPx, lPx, wPx);

      // Subtle emerald corner tick for reviewed_accepted drafts
      if (rs === "reviewed_accepted" && !isSelected) {
        ctx.setLineDash([]);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(-0.5 * lPx - 2, -0.5 * wPx - 2, lPx + 4, wPx + 4);
      }

      // Heading indicator arrow on +X front edge
      ctx.setLineDash([]);
      ctx.strokeStyle = isSelected ? "#ffffff" : color;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(0.5 * lPx + 7, 0);
      ctx.stroke();

      // Open QA issue halo
      if (openIssueTrackIds.has(box.track_id)) {
        ctx.strokeStyle = "#f43f5e";
        ctx.lineWidth = 2;
        ctx.strokeRect(-0.5 * lPx - 4, -0.5 * wPx - 4, lPx + 8, wPx + 8);
      }

      // Edit handles when selected & editable
      if (isSelected && this.editable) {
        const rotHandleX = 0.5 * lPx + Math.max(8, 12);
        ctx.fillStyle = "#22d3ee";
        ctx.beginPath();
        ctx.arc(rotHandleX, 0, 5, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(-3.5, -0.5 * wPx - 3.5, 7, 7);
        ctx.fillRect(-0.5 * lPx - 3.5, -3.5, 7, 7);
      }
      ctx.restore();

      // Compact label above box (flag needs_categorization or unknown visibility)
      let labelText = box.track_id;
      if (box.source === "preview") labelText += " [preview]";
      else if (box.needs_categorization) labelText += " [?]";
      else if (box.granularity === "detector_coarse") labelText += " [C]";
      if (box.visibility === "unknown") labelText += " !vis";
      ctx.fillStyle = isSelected ? "#ffffff" : color;
      ctx.font = "600 11px 'Be Vietnam Pro', sans-serif";
      ctx.fillText(labelText, cx + 6, cy - 0.5 * Math.max(wPx, lPx) - 4);
    }

    // Open QA spatial pins on this frame
    for (const iss of this.issues) {
      if (iss.status !== "open" || iss.pin_lidar_x === null || iss.pin_lidar_y === null) continue;
      const [px, py] = this.worldToScreen(iss.pin_lidar_x, iss.pin_lidar_y);
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Active draw-box preview
    if (this._drag && this._drag.kind === "draw") {
      const d = this._drag;
      const [sx0, sy0] = this.worldToScreen(d.startX, d.startY);
      const [sx1, sy1] = this.worldToScreen(d.currX, d.currY);
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(sx0, sy0);
      ctx.lineTo(sx1, sy1);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx0, sy0, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#22d3ee";
      ctx.fill();
    }

    ctx.restore();
    this._updateHud();
  }
}
