import { practiceSteps } from "./practice.js";
import { Trial } from "./benchmark.js";
import { renderCoverage, renderLifetime, renderNotifications } from "./review.js";
import { sourceNamespace, localSaveStatus, localMode } from "./local-session.js";
import {renderSupport} from "./support.js";
import {renderCamera, renderSections} from "./projections.js";
/* 3D Labeling Studio, Risk-Ranked Segment Review & QA/QC controller (#/scenes/<token>). */

import { api } from "./api.js";
import {
  appState,
  clearChildren,
  el,
  formatCategoryShort,
  formatElapsed,
  formatStatus,
  getClassColor,
  showToast,
  trackName,
  getClassDefaultSize,
} from "./state.js";
import { Lidar3DViewer, trackColor } from "./viewer3d.js";

const EDITABLE_STATUSES = new Set(["todo", "pre_labeled", "in_labeling", "rework"]);
const CUSTOM_OPTION_VALUE = "__custom__";

function lidarRotationAtYaw(box, yawDeg) {
  const [w, x, y, z] = box.rotation_lidar_wxyz;
  const half = (yawDeg - box.yaw_lidar_deg) * Math.PI / 360;
  const c = Math.cos(half);
  const s = Math.sin(half);
  return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w];
}

export class StudioController {
  constructor() {
    this.sceneToken = null;
    this.sceneData = null;
    this.frameData = null;
    this.segmentsData = { segments: [], summary: {}, intermediate_proposals: [], reid_candidates: [] };
    this.qcData = { warnings: [], summary: { total: 0 } };
    this.frameIndex = 0;
    if (this.draftBox?.isNew && this.selectedTrackId === this.draftBox.track_id) this.selectedTrackId = null;
    this.draftBox = null;
    this.draftDirty = false;
    this.savingBox = false;
    this.selectedTrackId = null;
    this.classFilter = "all";
    this.tool = "select";
    this.leftTab = "tracks";
    this.hiddenPreviews = new Set();
    this.playTimer = null;
    this.frameAbort = null;
    this.pendingPin = null;
    this.exportFmt = "standard";
    this.lastExport = null;
    this._trackModalOp = null;
    this._reasonAction = null;

    this.viewer3d = null;
    this.lidarMode = "overview";
    this.trial = new Trial(this);
    this._bindEvents();
  }

  _bindEvents() {
    document.querySelectorAll(".rail-tab[data-rail]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._switchLeftTab(btn.dataset.rail);
      });
    });

    document.getElementById("class-filter-select")?.addEventListener("change", (ev) => {
      this.classFilter = ev.target.value || "all";
      this._applyFrameDisplayFilters();
      this._renderTrackList();
      this._renderTimeline();
    });

    document.getElementById("track-filter-input")?.addEventListener("input", () => {
      this._renderTrackList();
    });

    document.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.addEventListener("click", () => this.setTool(btn.dataset.tool));
    });

    this._bindLidarControls();

    document.getElementById("btn-prev-frame")?.addEventListener("click", () => this.stepFrame(-1));
    document.getElementById("btn-next-frame")?.addEventListener("click", () => this.stepFrame(1));
    document.getElementById("btn-play-toggle")?.addEventListener("click", () => this.togglePlay());
    for (const id of ["rgb-boxes","rgb-points"]) {
      document.getElementById(id).onchange = () => renderCamera(this,this._selectedFrameBox());
    }
    document.getElementById("zoom-out").onclick = () => {
      this.largeCamera = null;
      this.trial.camera();
      renderCamera(this, this._selectedFrameBox());
    };
    document.getElementById("btn-reset-cam")?.addEventListener("click", () => this._resetCameras());
    document.getElementById("btn-focus-box")?.addEventListener("click", () => this._focusSelected());
    document.getElementById("btn-undo")?.addEventListener("click", () => this._handleUndo());
    document.getElementById("btn-conflict-reload")?.addEventListener("click", () => {
      if (this.allowNavigation()) this.reloadAll();
    });
    document.getElementById("btn-retry-frame").addEventListener("click", () => this.loadFrame(this.frameIndex));

    document.getElementById("btn-discover-intermediate")?.addEventListener("click", () => {
      if (window.confirm("Tạo gợi ý chưa phân lớp trên toàn cảnh? Cây và công trình có thể tạo nhiều hộp sai.")) {
        this._runTrackOp({ op: "discover_intermediate" });
      }
    });
    document.getElementById("btn-accept-frame-prelabels")?.addEventListener("click", () =>
      window.confirm("Chuyển toàn bộ gợi ý của khung này thành mốc?") && this._runTrackOp({ op: "accept_prelabels", scope: "frame", frame_index: this.frameIndex }),
    );
    document.getElementById("btn-accept-scene-prelabels")?.addEventListener("click", () =>
      window.confirm("Chuyển gợi ý trên toàn cảnh thành mốc?") && this._runTrackOp({ op: "accept_prelabels", scope: "scene", keyframe_stride: 1 }),
    );

    // Scoped batch approval preview & apply
    document.getElementById("btn-batch-preview")?.addEventListener("click", () => this._runBatchReview(true));
    document.getElementById("btn-batch-apply")?.addEventListener("click", () => this._runBatchReview(false));

    const bindAutoInterp = (id) => {
      document.getElementById(id)?.addEventListener("change", (ev) =>
        this._updateSettings({ auto_interpolate: ev.target.checked }),
      );
    };
    bindAutoInterp("toggle-auto-interp");
    bindAutoInterp("toggle-auto-interp-active");

    const bindCurveMode = (id) => {
      document.getElementById(id)?.addEventListener("change", (ev) =>
        this._updateSettings({ curve_mode: ev.target.value }),
      );
    };
    bindCurveMode("select-curve-mode");
    bindCurveMode("select-curve-mode-active");

    document.getElementById("insp-class")?.addEventListener("change", (ev) => {
      const val = ev.target.value;
      const customWrap = document.getElementById("insp-custom-class-wrap");
      if (customWrap) customWrap.hidden = val !== CUSTOM_OPTION_VALUE;
    });

    document.getElementById("insp-visibility")?.addEventListener("change", (ev) => {
      const warn = document.getElementById("insp-visibility-warn");
      if (warn) warn.hidden = ev.target.value !== "unknown";
    });

    document.getElementById("inspector-form").addEventListener("input", () => this._readDraftFields());
    document.getElementById("inspector-form").addEventListener("submit", (event) => event.preventDefault());
    document.getElementById("btn-cancel-draft").addEventListener("click", () => this.cancelDraft());
    addEventListener("egoflow-rear", (event) => {
      this.rearSection = event.detail;
      if (this.frameData) renderSections(this, this._selectedFrameBox());
    });
    addEventListener("egoflow-keyframe", (event) => this._jumpKeyframe(event.detail));
    document.getElementById("view-studio").addEventListener("egoflow-jump", (event) => this.loadFrame(event.detail));
    addEventListener("beforeunload", (event) => {
      if (this.draftDirty || this.savingBox || this.trial.running) {
        event.preventDefault();
        event.returnValue = true;
      }
    });

    document.getElementById("btn-confirm-keyframe")?.addEventListener("click", () => this._confirmKeyframe());
    document.getElementById("btn-end-track-here").addEventListener("click", () => this._endTrackHere());
    document.getElementById("btn-delete-box")?.addEventListener("click", () => this._deleteCurrentBox());
    document.getElementById("btn-prop-fwd")?.addEventListener("click", () => this._propagate("forward"));
    document.getElementById("btn-prop-back")?.addEventListener("click", () => this._propagate("backward"));

    document.getElementById("btn-op-accept-segment")?.addEventListener("click", () => {
      if (!this.selectedTrackId) return;
      const seg = this._findSegmentForTrackAtFrame(this.selectedTrackId, this.frameIndex);
      this._runTrackOp({
        op: "accept_segment",
        track_id: this.selectedTrackId,
        start_frame: seg ? seg.start_frame : undefined,
        end_frame: seg ? seg.end_frame : undefined,
      });
    });
    document.getElementById("btn-op-reject-box")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "reject_box", track_id: this.selectedTrackId, frame_index: this.frameIndex });
      }
    });
    document.getElementById("btn-op-mark-absence")?.addEventListener("click", () => this._openAbsenceModal());
    document.getElementById("btn-op-clear-absence")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "clear_absence", track_id: this.selectedTrackId });
      }
    });
    document.getElementById("btn-op-resolve-reid")?.addEventListener("click", () => this._openReidModal());
    document.getElementById("btn-op-accept-track")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "accept_prelabels", scope: "track", track_id: this.selectedTrackId });
      }
    });
    document.getElementById("btn-op-sync-size")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "sync_size", track_id: this.selectedTrackId, frame_index: this.frameIndex });
      }
    });
    document.getElementById("btn-op-interp")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "interpolate", track_id: this.selectedTrackId });
      }
    });
    document.getElementById("btn-op-trunc-after")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "truncate", track_id: this.selectedTrackId, frame_index: this.frameIndex, direction: "after" });
      }
    });
    document.getElementById("btn-op-trunc-before")?.addEventListener("click", () => {
      if (this.selectedTrackId) {
        this._runTrackOp({ op: "truncate", track_id: this.selectedTrackId, frame_index: this.frameIndex, direction: "before" });
      }
    });
    document.getElementById("btn-op-delete-track")?.addEventListener("click", () => {
      if (this.selectedTrackId && window.confirm("Xóa toàn bộ mốc và nhãn của " + this.selectedTrackId + "?")) {
        this._runTrackOp({ op: "delete_track", track_id: this.selectedTrackId });
      }
    });

    document.getElementById("btn-op-split")?.addEventListener("click", () => this._openTrackModal("split"));
    document.getElementById("btn-op-merge")?.addEventListener("click", () => this._openTrackModal("merge"));

    document.getElementById("form-absence")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!this.selectedTrackId) return;
      const sf = Number(document.getElementById("absence-start").value);
      const ef = Number(document.getElementById("absence-end").value);
      const reason = document.getElementById("absence-reason").value || "occluded";
      const note = document.getElementById("absence-note").value.trim();
      document.getElementById("dialog-absence")?.close();
      await this._runTrackOp({
        op: "mark_absence",
        track_id: this.selectedTrackId,
        start_frame: sf,
        end_frame: ef,
        reason,
        note,
      });
    });

    document.getElementById("form-reid")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!this.selectedTrackId) return;
      const targetId = document.getElementById("reid-target-select").value;
      const action = document.getElementById("reid-action-select").value || "merge";
      if (!targetId) return;
      document.getElementById("dialog-reid")?.close();
      await this._runTrackOp({
        op: "resolve_reid",
        track_id: this.selectedTrackId,
        target_track_id: targetId,
        action,
      });
    });

    document.getElementById("form-track-modal")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!this.selectedTrackId || !this._trackModalOp) return;
      if (this._trackModalOp === "split") {
        const newId = document.getElementById("track-modal-new-id").value.trim() || null;
        document.getElementById("dialog-track-modal")?.close();
        await this._runTrackOp({
          op: "split",
          track_id: this.selectedTrackId,
          frame_index: this.frameIndex,
          new_track_id: newId,
        });
      } else if (this._trackModalOp === "merge") {
        const targetId = document.getElementById("track-modal-merge-select").value;
        if (!targetId) return;
        document.getElementById("dialog-track-modal")?.close();
        await this._runTrackOp({
          op: "merge",
          track_id: this.selectedTrackId,
          target_track_id: targetId,
        });
      }
    });

    // QA & QC
    document.getElementById("btn-run-qc-points")?.addEventListener("click", () => this._refreshQc(true));
    document.getElementById("btn-new-issue")?.addEventListener("click", () => this._openIssueModalWithPin(null, null));

    document.getElementById("form-issue")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!this.sceneData || !this.allowNavigation()) return;
      const payload = {
        base_revision: this.sceneData.scene.revision,
        frame_index: Number(document.getElementById("issue-frame").value),
        track_id: document.getElementById("issue-track").value.trim() || null,
        issue_type: document.getElementById("issue-type").value,
        severity: document.getElementById("issue-severity").value,
        comment: document.getElementById("issue-comment").value.trim(),
        pin_lidar_x: this.pendingPin ? this.pendingPin[0] : null,
        pin_lidar_y: this.pendingPin ? this.pendingPin[1] : null,
      };
      try {
        await api.createIssue(this.sceneToken, payload);
        this.pendingPin = null;
        document.getElementById("dialog-issue")?.close();
        this.setTool("select");
        showToast("QA issue created.", "ok");
        await this.reloadAll();
      } catch (err) {
        this._handleApiError(err);
      }
    });

    document.getElementById("form-reason")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!this._reasonAction || !this.sceneData) return;
      const reason = document.getElementById("reason-input").value.trim();
      document.getElementById("dialog-reason")?.close();
      await this._executeWorkflow(this._reasonAction, reason);
    });

    // Audit & Export
    document.getElementById("btn-open-audit")?.addEventListener("click", () => this._openAuditDialog());
    document.getElementById("btn-open-export")?.addEventListener("click", () => this._openExportDialog());

    document.querySelectorAll("[data-export-fmt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.exportFmt = btn.dataset.exportFmt;
        document.querySelectorAll("[data-export-fmt]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        this._loadExportPreview();
      });
    });

    document.getElementById("btn-export-copy")?.addEventListener("click", async () => {
      if (!this.lastExport) return;
      try {
        await navigator.clipboard.writeText(JSON.stringify(this.lastExport.payload, null, 2));
        showToast("Copied export JSON.", "ok");
      } catch (_e) {
        showToast("Clipboard unavailable.", "error");
      }
    });

    document.getElementById("btn-export-download")?.addEventListener("click", () => {
      if (!this.lastExport || !this.sceneData) return;
      this.trial.event("export", {format:this.exportFmt,sha256:this.lastExport.sha256});
      const blob = new Blob([JSON.stringify(this.lastExport.payload, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${this.sceneData.scene.name}_${this.exportFmt}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    document.getElementById("btn-export-release")?.addEventListener("click", async () => {
      if (!this.sceneData) return;
      try {
        const res = await api.releaseScene(this.sceneToken, {
          format: this.exportFmt,
          base_revision: this.sceneData.scene.revision,
        });
        this.lastExport = res;
        showToast(`Released export (${res.sha256.slice(0, 10)}).`, "ok");
        await this.reloadAll();
        this._renderExportDialogPayload();
      } catch (err) {
        this._handleApiError(err);
      }
    });

    // Global keyboard shortcuts (strictly disabled when typing or dialog open)
    window.addEventListener("keydown", (ev) => {
      if (!this.sceneToken) return;
      const active = document.activeElement;
      if (
        active &&
        (active.tagName === "INPUT" ||
          active.tagName === "TEXTAREA" ||
          active.tagName === "SELECT" ||
          active.isContentEditable)
      ) {
        return;
      }
      if (document.querySelector("dialog[open], #workspace-settings:popover-open, #lidar-settings:popover-open")) return;
      if (ev.key === "Escape" && this.tool !== "select") {
        this.setTool("select");
        return;
      }
      if (ev.key === "Escape" && this.draftDirty) {
        ev.preventDefault();
        this.cancelDraft();
        return;
      }

      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        this._handleUndo();
        return;
      }

      const key = ev.key.toLowerCase();
      if (key === "a" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        this.stepFrame(-1);
      } else if (key === "d" || ev.key === "ArrowRight") {
        ev.preventDefault();
        this.stepFrame(1);
      } else if (key === "q") {
        ev.preventDefault();
        this._jumpKeyframe(-1);
      } else if (key === "e") {
        ev.preventDefault();
        this._jumpKeyframe(1);
      } else if (ev.key === " ") {
        ev.preventDefault();
        this.togglePlay();
      } else if (key === "v") {
        this.setTool("select");
      } else if (key === "n") {
        this.setTool("draw");
      } else if (key === "c" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        this.setTool("center");
      } else if (key === "i") {
        this.setTool("pin");
      } else if (key === "w") {
        this._propagate("forward");
      } else if (key === "s") {
        this._propagate("backward");
      } else if (key === "r") {
        this._resetCameras();
      } else if (key === "k") {
        if (this.selectedTrackId && this._selectedFrameBox() && this._isEditable()) {
          ev.preventDefault();
          this._confirmKeyframe();
        }
      } else if (ev.key === "Delete" || ev.key === "Backspace") {
        if (this._selectedFrameBox()) {
          ev.preventDefault();
          this._deleteCurrentBox();
        }
      }
    });
  }

  _switchLeftTab(tabName) {
    this.leftTab = tabName;
    document.querySelectorAll(".rail-tab[data-rail]").forEach((b) => {
      const active = b.dataset.rail === tabName;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.getElementById("panel-tracks").hidden = tabName !== "tracks";
    document.getElementById("panel-classes").hidden = tabName !== "classes";
    document.getElementById("panel-segments").hidden = tabName !== "segments";
    document.getElementById("panel-qa").hidden = tabName !== "qa";
  }

  async enter(sceneToken) {
    this.trial.bind(sceneToken);
    if (this.sceneToken !== sceneToken) {
      this.stopPlay();
      this.frameAbort?.abort();
      this.frameData = null;
      this.viewer3d?.resetScene();
      document.getElementById("rgb-grid").replaceChildren();
      renderSections(this, null);
      document.getElementById("lidar-preset").value = "perspective";
    }
    this.largeCamera = null;
    this._clearDraft();
    this.sceneToken = sceneToken;
    this.hiddenPreviews.clear();
    this._switchLeftTab("tracks");
    const position = JSON.parse(sessionStorage.getItem(sourceNamespace() + ":position") || "null");
    this.resumed = position?.token === sceneToken && Number.isInteger(position.frame);
    this.frameIndex = this.resumed ? position.frame : 0;
    this.selectedTrackId = this.resumed ? position.track : null;
    document.getElementById("track-filter-input").value = "";
    this.classFilter = "all";
    this._populateClassSelect();
    this.initViewer();
    this.setTool("select");
    document.getElementById("studio-crumb").hidden = false;
    document.getElementById("studio-workflow-actions").hidden = false;
    await this.reloadAll();
  }

  leave() {
    this.trial.stop("scene_changed");
    this.stopPlay();
    this.frameAbort?.abort();
    this.sceneToken = null;
    this.sceneData = null;
    this.frameData = null;
    this.segmentsData = { segments: [], summary: {}, intermediate_proposals: [], reid_candidates: [] };
    document.getElementById("studio-crumb").hidden = true;
    document.getElementById("studio-workflow-actions").hidden = true;
    if (this.viewer3d) {
      this.viewer3d.clearFrame();
      this.viewer3d.dispose();
      this.viewer3d = null;
      const mount = document.getElementById("three-mount");
      if (mount) clearChildren(mount);
    }
  }

  _populateClassSelect(extraCategories = []) {
    const sel = document.getElementById("insp-class");
    if (!sel) return;
    const prevVal = sel.value;
    clearChildren(sel);

    const natives = appState.taxonomy?.native_categories || [];
    const vehicles = [];
    const vrus = [];
    const movableStatic = [];
    const others = [];

    for (const nat of natives) {
      const cat = nat.nuscenes_category || nat.name;
      if (cat.startsWith("vehicle.bicycle") || cat.startsWith("vehicle.motorcycle") || cat.startsWith("human.") || cat === "animal") {
        vrus.push(nat);
      } else if (cat.startsWith("vehicle.")) {
        vehicles.push(nat);
      } else if (cat.startsWith("movable_object.") || cat.startsWith("static_object.")) {
        movableStatic.push(nat);
      } else {
        others.push(nat);
      }
    }

    const addGroup = (label, items) => {
      if (!items.length) return;
      const grp = el("optgroup", { label });
      for (const item of items) {
        const val = item.nuscenes_category || item.name;
        grp.appendChild(el("option", { value: val }, item.label || val));
      }
      sel.appendChild(grp);
    };

    if (natives.length > 0) {
      addGroup("Vehicles", vehicles);
      addGroup("VRUs / Pedestrians & Animals", vrus);
      addGroup("Movable & Static Objects", movableStatic);
      if (others.length) addGroup("Other Native", others);
    } else {
      addGroup("Classes", appState.taxonomy?.classes || []);
    }

    const draw = document.getElementById("draw-class");
    const prev = draw.value || "vehicle.car";
    draw.replaceChildren(...Array.from(sel.children, group => group.cloneNode(true)));
    if ([...draw.options].some(o => o.value === prev)) draw.value = prev;
    const list = document.getElementById("class-list");
    const counts = this.sceneData?.class_counts_scene || {};
    list.replaceChildren(...Array.from(draw.options, option =>
      el("button", {
        type: "button", title: option.value, "aria-pressed": String(option.selected),
        onclick: () => {
          draw.value = option.value;
          draw.dispatchEvent(new Event("change"));
          this._switchLeftTab("tracks");
        },
      }, el("span", {class:"track-dot", style:"background:"+getClassColor(option.value)}),
      option.textContent, el("small", {}, String(counts[option.value] || 0)))));
    draw.onchange = () => {
      Array.from(list.children).forEach((button,i) => button.setAttribute("aria-pressed", String(i === draw.selectedIndex)));
      draw.blur();
    };

    const coarseGrp = el("optgroup", { label: "Coarse Detector Labels" });
    coarseGrp.appendChild(el("option", { value: "pedestrian" }, "Pedestrian — Coarse (pedestrian)"));
    coarseGrp.appendChild(el("option", { value: "bus" }, "Bus — Coarse (bus)"));
    coarseGrp.appendChild(el("option", { value: "proposal.class_agnostic" }, "Class-Agnostic Proposal"));
    sel.appendChild(coarseGrp);

    const customGrp = el("optgroup", { label: "Custom / Future Category" });
    const knownVals = new Set([...sel.options].map((o) => o.value));
    for (const extra of extraCategories) {
      if (extra && !knownVals.has(extra)) {
        customGrp.appendChild(el("option", { value: extra }, extra));
        knownVals.add(extra);
      }
    }
    customGrp.appendChild(el("option", { value: CUSTOM_OPTION_VALUE }, "+ Custom category..."));
    sel.appendChild(customGrp);

    if (prevVal && [...sel.options].some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    } else {
      sel.value = "vehicle.car";
    }
  }

  _populateClassFilterSelects() {
    const counts = this.sceneData?.class_counts_scene || {};
    const categories = Object.keys(counts).sort();
    const totalTracks = this.sceneData?.tracks?.length || 0;

    const trackSel = document.getElementById("class-filter-select");
    if (trackSel) {
      const prev = this.classFilter;
      clearChildren(trackSel);
      trackSel.appendChild(el("option", { value: "all" }, `Mọi loại (${totalTracks} vật thể)`));
      for (const cat of categories) {
        const tag =
          cat === "proposal.class_agnostic"
            ? " [Chưa phân lớp]"
            : cat === "pedestrian" || cat === "bus"
              ? " [COARSE]"
              : "";
        trackSel.appendChild(el("option", { value: cat }, `${cat}${tag} (${counts[cat]})`));
      }
      if (prev !== "all" && !categories.includes(prev)) {
        this.classFilter = "all";
      }
      trackSel.value = this.classFilter;
    }

    const batchSel = document.getElementById("batch-filter-class");
    if (batchSel) {
      const prevB = batchSel.value || "all";
      clearChildren(batchSel);
      batchSel.appendChild(el("option", { value: "all" }, "All classes"));
      for (const cat of categories) {
        batchSel.appendChild(el("option", { value: cat }, `${cat} (${counts[cat]})`));
      }
      batchSel.value = [...batchSel.options].some((o) => o.value === prevB) ? prevB : "all";
    }

    // Ensure any custom categories present in scene are selectable in Inspector
    this._populateClassSelect(categories);
  }

  _bindLidarControls() {
    const byId = id => document.getElementById(id);
    addEventListener("egoflow-zoom", ({detail: {pane, factor}}) => {
      if (pane === "main") this.viewer3d?.zoom(factor);
      else if (pane === "rgb") byId("rgb-grid").querySelector("canvas")?.zoomBy?.(factor);
      else byId("pane-" + pane).querySelector("canvas")?.zoomBy?.(factor);
    });
    for (const button of document.querySelectorAll("[data-lidar-mode]")) {
      button.addEventListener("click", () => {
        this.lidarMode = button.dataset.lidarMode;
        for (const option of document.querySelectorAll("[data-lidar-mode]")) {
          option.setAttribute("aria-pressed", String(button === option));
        }
        byId("lidar-box-toggle").hidden = this.lidarMode === "annotation";
        this._syncLidarSettings();
      });
    }
    for (const button of document.querySelectorAll("[data-lidar-rotate]")) {
      button.addEventListener("click", () => this.viewer3d?.rotate(Number(button.dataset.lidarRotate)));
    }
    byId("lidar-preset").addEventListener("change", event => this.viewer3d?.setPreset(event.target.value));
    byId("lidar-reset").addEventListener("click", () => this._resetCameras());
    byId("lidar-focus").addEventListener("click", () => this._focusSelected());
    for (const id of ["lidar-overview-boxes", "lidar-color", "lidar-size", "lidar-brightness", "lidar-dim", "lidar-free-orbit"]) {
      byId(id).addEventListener("input", () => this._syncLidarSettings());
    }
    const canvasPane = byId("three-wrap");
    const fullscreen = byId("lidar-fullscreen");
    fullscreen.hidden = !document.fullscreenEnabled;
    fullscreen.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement === canvasPane) await document.exitFullscreen();
        else await canvasPane.requestFullscreen();
      } catch (_error) {
        showToast("Không mở được toàn màn hình. Hãy dùng nút phóng to ô LiDAR.", "error");
      }
    });
    document.addEventListener("fullscreenchange", () => {
      const active = document.fullscreenElement === canvasPane;
      const title = active ? "Thoát toàn màn hình LiDAR" : "Toàn màn hình LiDAR";
      fullscreen.setAttribute("aria-pressed", String(active));
      fullscreen.setAttribute("aria-label", title);
      fullscreen.title = title;
      this.viewer3d?.resize();
    });
  }

  _syncLidarSettings() {
    const byId = id => document.getElementById(id);
    this.viewer3d?.setDisplay(this.lidarMode, byId("lidar-overview-boxes").checked);
    this.viewer3d?.configure({
      color: byId("lidar-color").value,
      size: byId("lidar-size").valueAsNumber,
      brightness: byId("lidar-brightness").valueAsNumber,
      freeOrbit: byId("lidar-free-orbit").checked,
      dim: byId("lidar-dim").checked,
    });
  }

  initViewer() {
    if (!this.viewer3d) {
      this.viewer3d = new Lidar3DViewer(
        document.getElementById("three-mount"),
        document.getElementById("three-fallback"),
        (id, focus) => {
          if (!this._selectTrack(id)) return;
          if (focus) this._focusSelected();
        },
        document.getElementById("lidar-rgb-status"),
      );
      this._syncLidarSettings();
    }
    this.viewer3d.setVisible(true);
  }

  setTool(tool) {
    const center = tool === "center";
    const selected = this._selectedFrameBox();
    if (tool !== "select") {
      if (center && (!selected || !this._isEditable() || this.savingBox)) return;
      if (!center && !this.allowNavigation()) return;
      if (tool === "draw" && ["todo","pre_labeled"].includes(this.sceneData?.scene.status)) {
        showToast("Bấm Nhận cảnh trước khi vẽ.", "error");
        return;
      }
      if (tool === "draw" && !this._isEditable()) return;
      this.stopPlay();
      this._showLidar();
      document.querySelector('[data-lidar-mode="annotation"]').click();
    }
    const category = document.getElementById("draw-class");
    if (center) {
      document.getElementById("lidar-preset").value="top";
      this.viewer3d?.placementView(selected);
    }
    this.viewer3d?.setTool(center ? "pin" : tool, () => getClassDefaultSize(category.value),
      geometry => this._createDrawnBox(geometry, category.value),
      (x,y) => {
        this.setTool("select");
        if (!center) return this._openIssueModalWithPin(x,y);
        if (this._selectedFrameBox() !== selected) return;
        this.trial.event("move_center");
        this._editDraftGeometry({...selected,center_lidar_xyz:[x,y,selected.center_lidar_xyz[2]]});
        this._focusSelected();
      });
    const hint=document.getElementById("draw-hint");
    hint.hidden = tool !== "draw" && !center;
    hint.textContent = center ? "Nhấp tâm mới trên LiDAR · Esc hủy" : "Kéo từ đuôi đến đầu trên LiDAR · Esc hủy";
    this.tool = tool;
    document.querySelectorAll("[data-tool]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.tool === tool);
    });
  }

  _rememberPosition() {
    if (!this.sceneToken || !this.frameData || this.draftBox?.isNew) return;
    sessionStorage.setItem(sourceNamespace() + ":position", JSON.stringify(
      {token:this.sceneToken, frame:this.frameIndex, track:this.selectedTrackId}));
  }

  _frameBoxes() {
    const boxes = [...(this.frameData?.boxes || []), ...(this.frameData?.previews || []).filter(b=>!this.hiddenPreviews.has(b.track_id))];
    if (this.draftBox?.isNew) return [...boxes, this.draftBox];
    return this.draftBox ? boxes.map(box => box.track_id === this.draftBox.track_id ? this.draftBox : box) : boxes;
  }

  _filteredFrameBoxes() {
    const boxes = this._frameBoxes();
    if (this.classFilter === "all") return boxes;
    return boxes.filter((b) => (b.nuscenes_category || b.class_name) === this.classFilter);
  }

  _filteredSceneTracks() {
    const tracks = this.sceneData?.tracks || [];
    const textFilter = (document.getElementById("track-filter-input")?.value || "").trim().toLowerCase();
    return tracks.filter((t) => {
      if (this.classFilter !== "all") {
        if ((t.nuscenes_category || t.class_name) !== this.classFilter) {
          return false;
        }
      }
      if (textFilter) {
        return (
          trackName(t).toLowerCase().includes(textFilter) || t.track_id.toLowerCase().includes(textFilter) ||
          t.class_name.toLowerCase().includes(textFilter) ||
          (t.nuscenes_category || "").toLowerCase().includes(textFilter)
        );
      }
      return true;
    });
  }

  _applyFrameDisplayFilters() {
    if (!this.frameData) return;
    this._renderGuidance();
    const visibleBoxes = this._filteredFrameBoxes();
    this.viewer3d?.setFrameData({
      points: this.frameData.points_xyz,
      boxes: visibleBoxes,
      selectedTrackId: this.selectedTrackId,
      sceneToken: this.sceneToken,
      frame: this.frameData.frame,
    });
    this._renderCounters();
  }

  _renderCounters() {
    const allFrameBoxes = this._frameBoxes().length;
    const visFrameBoxes = this._filteredFrameBoxes().length;
    const totalTracks = this.sceneData?.tracks?.length || 0;
    const filteredTracks = this._filteredSceneTracks().length;

    const visEl = document.getElementById("counter-visible-frame");
    const trkEl = document.getElementById("counter-scene-tracks");
    if (visEl) visEl.textContent = `Khung này: ${visFrameBoxes} / ${allFrameBoxes}`;
    if (trkEl) trkEl.textContent = `Cả cảnh: ${filteredTracks} / ${totalTracks}`;

    const tlCount = document.getElementById("timeline-box-count");
    if (tlCount) {
      tlCount.textContent = `Khung này: ${visFrameBoxes} / ${allFrameBoxes} · Vật thể: ${filteredTracks} / ${totalTracks}`;
    }
  }

  async reloadAll() {
    if (!this.sceneToken) return;
    const sceneToken = this.sceneToken;
    try {
      document.getElementById("conflict-banner").hidden = true;
      const [scData, qcRes, segRes] = await Promise.all([
        api.getScene(this.sceneToken),
        api.runQc(this.sceneToken, false),
        api.getSegments(this.sceneToken),
      ]);
      if (sceneToken !== this.sceneToken) return;
      this.sceneData = scData;
      this.trial.snapshotWarnings();
      if (this.selectedTrackId && !scData.tracks.some(t=>t.track_id===this.selectedTrackId)) {
        this.selectedTrackId = null;
      }
      this.qcData = qcRes;
      this.segmentsData = segRes;
      if (this.frameIndex >= scData.scene.frame_count) {
        this.frameIndex = Math.max(0, scData.scene.frame_count - 1);
      }
      this._populateClassFilterSelects();
      this._renderSceneChrome();
      await this.loadFrame(this.frameIndex, true);
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async loadFrame(idx, fromSave = false) {
    if (!this.sceneToken || !this.sceneData || (!fromSave && !this.allowNavigation())) return;
    if (this.tool==="center") this.setTool("select");
    if (idx !== this.frameIndex) this.hiddenPreviews.clear();
    this.frameIndex = Math.max(0, Math.min(this.sceneData.scene.frame_count - 1, idx));
    const clamped = this.frameIndex;
    const sceneToken = this.sceneToken;
    this.frameAbort?.abort();
    this.frameAbort = new AbortController();
    const request = this.frameAbort;
    const started = performance.now();
    const timed = this.trial.running;
    this.frameData = null;
    this.trial.camera();
    this.viewer3d?.setFrameData({});
    document.getElementById("rgb-grid").replaceChildren();
    renderSections(this, null);
    this._renderInspector();
    const loading = document.getElementById("frame-message");
    loading.hidden = false;
    loading.firstElementChild.textContent = `Đang tải F${clamped}…`;
    document.getElementById("btn-retry-frame").hidden = true;

    try {
      const data = await api.getFrame(sceneToken, clamped, {stride: 1, signal: request.signal});
      if (request !== this.frameAbort || sceneToken !== this.sceneToken) return;
      this.frameData = data;
      loading.hidden = true;
      if (!this.selectedTrackId && data.frame.camera_channels.length && data.boxes.length) {
        this.selectedTrackId = data.boxes[0].track_id;
      }
      this._applyFrameDisplayFilters();
      this._renderTrackList();
      this._renderTimeline();
      this._renderInspector();
      this._renderPrelabelButtons();
      this._rememberPosition();
      renderNotifications(this);
      if (timed) this.trial.ready(request, started);
    } catch (err) {
      if (err.name === "AbortError" || request !== this.frameAbort) return;
      this.trial.event("frame_failed");
      loading.firstElementChild.textContent = `Không tải được F${clamped}.`;
      document.getElementById("btn-retry-frame").hidden = false;
      this._handleApiError(err);
    }
  }

  stepFrame(delta) {
    if (!this.sceneData) return;
    const next = Math.max(
      0,
      Math.min(this.sceneData.scene.frame_count - 1, this.frameIndex + delta),
    );
    if (next !== this.frameIndex) {
      this.loadFrame(next);
    }
  }

  togglePlay() {
    if (this.playTimer) {
      this.stopPlay();
      return;
    }
    if (!this.allowNavigation()) return;
    const btn = document.getElementById("btn-play-toggle");
    if (btn) btn.textContent = "Dừng";
    const tick = async () => {
      const timer = this.playTimer;
      if (!timer || !this.sceneData) return;
      const next = (this.frameIndex + 1) % this.sceneData.scene.frame_count;
      await this.loadFrame(next);
      if (this.playTimer !== timer) return;
      if (!this.frameData) return this.stopPlay();
      this.playTimer = window.setTimeout(tick, 320);
    };
    this.playTimer = window.setTimeout(tick, 320);
  }

  stopPlay() {
    if (this.playTimer) {
      window.clearTimeout(this.playTimer);
      this.playTimer = null;
    }
    const btn = document.getElementById("btn-play-toggle");
    if (btn) btn.textContent = "Phát";
  }

  _jumpKeyframe(dir) {
    if (!this.selectedTrackId || !this.sceneData) return;
    const tr = this.sceneData.tracks.find((t) => t.track_id === this.selectedTrackId);
    if (!tr || !tr.keyframe_frames.length) return;
    const kfs = tr.keyframe_frames;
    if (dir > 0) {
      const nxt = kfs.find((f) => f > this.frameIndex);
      if (nxt !== undefined) this.loadFrame(nxt);
    } else {
      const prev = [...kfs].reverse().find((f) => f < this.frameIndex);
      if (prev !== undefined) this.loadFrame(prev);
    }
  }

  _isEditable() {
    return Boolean(this.sceneData && EDITABLE_STATUSES.has(this.sceneData.scene.status));
  }

  _selectedFrameBox() {
    if (!this.frameData || !this.selectedTrackId) return null;
    return this._frameBoxes().find((b) => b.track_id === this.selectedTrackId) || null;
  }

  _findSegmentForTrackAtFrame(trackId, frameIndex) {
    const segs = this.segmentsData?.segments || [];
    return (
      segs.find((s) => s.track_id === trackId && s.start_frame <= frameIndex && frameIndex <= s.end_frame) ||
      segs.find((s) => s.track_id === trackId) ||
      null
    );
  }

  _selectTrack(trackId) {
    if (trackId === this.selectedTrackId) return true;
    if (this.tool==="center") this.setTool("select");
    if (!this.allowNavigation()) return false;
    this.selectedTrackId = trackId;
    this._applyFrameDisplayFilters();
    this._renderTrackList();
    this._renderTimeline();
    this._renderInspector();
    this._rememberPosition();
    renderNotifications(this);
    return true;
  }

  _renderSceneChrome() {
    const sc = this.sceneData.scene;
    document.getElementById("studio-scene-name").textContent = sc.name;
    document.getElementById("studio-scene-name").title = sc.name;
    document.getElementById("sample-badge").textContent = localMode ?
      (sc.scene_token.startsWith("research-") ? "nuScenes · Mốc mẫu" : "nuScenes") : "Mô phỏng";
    const stCell = document.getElementById("studio-status-cell");
    stCell.textContent = formatStatus(sc.status);
    stCell.dataset.status = sc.status;
    document.getElementById("studio-rev-label").textContent = `rev ${sc.revision}`;

    const editable = this._isEditable();
    const lockedBanner = document.getElementById("locked-banner");
    lockedBanner.hidden = editable;
    if (!editable) {
      document.getElementById("locked-banner-text").textContent =
        ["todo", "pre_labeled"].includes(sc.status) ? "Bấm Nhận cảnh để bắt đầu gán nhãn." : formatStatus(sc.status);
    }

    document.getElementById("btn-undo").disabled = !editable || !this.sceneData.undo_available;
    const discBtn = document.getElementById("btn-discover-intermediate");
    if (discBtn) discBtn.disabled = !editable;
    const batchApplyBtn = document.getElementById("btn-batch-apply");
    if (batchApplyBtn) batchApplyBtn.disabled = !editable;

    for (const id of ["toggle-auto-interp", "toggle-auto-interp-active"]) {
      const elNode = document.getElementById(id);
      if (elNode) elNode.checked = Boolean(sc.auto_interpolate);
    }
    for (const id of ["select-curve-mode", "select-curve-mode-active"]) {
      const elNode = document.getElementById(id);
      if (elNode) elNode.value = sc.curve_mode;
    }

    this._renderWorkflowActions();
    this._renderTrackList();
    this._renderSegmentsPanel();
    this._renderQaPanel();
    this._renderSceneMetrics();
  }

  _renderWorkflowActions() {
    const wrap = document.getElementById("studio-workflow-actions");
    if (!wrap || !this.sceneData) return;
    clearChildren(wrap);
    const sc = this.sceneData.scene;
    const isReviewer = ["reviewer", "admin"].includes(appState.role);

    if (["todo", "pre_labeled"].includes(sc.status)) {
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm btn-primary", onclick: () => this._executeWorkflow("claim") },
          "Nhận cảnh",
        ),
      );
    } else if (sc.status === "in_labeling") {
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm", onclick: () => this._executeWorkflow("unclaim") },
          "Trả cảnh",
        ),
      );
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm btn-primary", onclick: () => this._openExportDialog() },
          "Kiểm tra và xuất",
        ),
      );
    } else if (sc.status === "rework") {
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm btn-primary", onclick: () => { if (confirm("Đã kiểm tra các hộp và đoạn dự đoán? Gửi cảnh cho người duyệt sẽ khóa chỉnh sửa đến khi có yêu cầu sửa.")) this._executeWorkflow("submit_qa"); } },
          "Gửi lại",
        ),
      );
    } else if (sc.status === "in_qa" && isReviewer) {
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm btn-danger", onclick: () => this._openReasonModal("request_rework", "Request Rework", "Reason for rework") },
          "Request Rework",
        ),
      );
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm btn-primary", onclick: () => this._executeWorkflow("approve") },
          "Approve Scene",
        ),
      );
    } else if ((sc.status === "approved" || sc.status === "exported") && isReviewer) {
      wrap.appendChild(
        el(
          "button",
          { type: "button", class: "btn btn-sm", onclick: () => this._openReasonModal("reopen", "Reopen Scene", "Reason for reopening") },
          "Reopen",
        ),
      );
    }
  }

  _makeStatusBadges(item) {
    const badges = [];
    const rs = item.review_state;
    if (item.source === "preview") {
      badges.push(el("span", { class: "badge badge-draft" }, "XEM TRƯỚC"));
    } else if (item.needs_categorization || rs === "needs_categorization") {
      badges.push(el("span", { class: "badge badge-needs-class" }, "Chưa phân lớp"));
    } else if (item.source === "keyframe" || rs === "confirmed") {
      badges.push(el("span", { class: "badge badge-anchor" }, "MỐC"));
    } else if (rs === "reviewed_accepted") {
      badges.push(el("span", { class: "badge badge-reviewed" }, "REVIEWED"));
    } else {
      badges.push(el("span", { class: "badge badge-draft" }, "CẦN DUYỆT"));
    }
    if (item.granularity === "detector_coarse") {
      badges.push(el("span", { class: "badge badge-coarse" }, "Lớp sơ bộ"));
    } else if (item.granularity === "custom_unknown") {
      badges.push(el("span", { class: "badge" }, "CUSTOM"));
    }
    if (item.has_sensor_coverage === false) {
      badges.push(el("span", { class: "badge badge-danger" }, "NO SENSOR"));
    }
    if (item.interval_recommendation === "accept_interval") {
      badges.push(el("span", { class: "badge badge-reviewed" }, "REC: ACCEPT"));
    } else if (item.interval_recommendation === "request_keyframe" && item.suggested_review_frame !== null && item.suggested_review_frame !== undefined) {
      badges.push(el("span", { class: "badge badge-coarse" }, `REC: ADD KF F${item.suggested_review_frame}`));
    }
    return badges;
  }

  _renderTrackList() {
    const listEl = document.getElementById("track-list");
    const countEl = document.getElementById("tracks-count");
    if (!listEl || !this.sceneData) return;
    clearChildren(listEl);

    const tracks = this._filteredSceneTracks();
    if (countEl) countEl.textContent = String(this.sceneData.tracks.length);
    this._renderCounters();

    if (tracks.length === 0) {
      listEl.appendChild(el("li", { class: "qa-item muted-text" }, this.sceneData.tracks.length ?
        "Không có vật thể phù hợp." : this.draftBox?.isNew ? "Hộp mới chưa lưu" : "Chọn lớp rồi nhấn N để vẽ."));
      return;
    }

    for (const tr of tracks) {
      const badges = [];
      if (tr.needs_categorization) badges.push(el("span", { class: "badge badge-needs-class" }, "Chưa phân lớp"));
      if (tr.granularity === "detector_coarse") badges.push(el("span", { class: "badge badge-coarse" }, "Lớp sơ bộ"));
      if (tr.review_state === "reviewed_accepted") badges.push(el("span", { class: "badge badge-reviewed" }, "REVIEWED"));
      if (tr.absence_intervals && tr.absence_intervals.length > 0) {
        badges.push(el("span", { class: "badge badge-danger" }, `ABS×${tr.absence_intervals.length}`));
      }

      const item = el(
        "li",
        {
          class: `track-item${tr.track_id === this.selectedTrackId ? " is-selected" : ""}`,
          tabindex: "0",
          title: tr.track_id,
          onclick: async event => {
            if (!this._selectTrack(tr.track_id)) return;
            const now = performance.now();
            const twice = event.detail === 2 || (this.lastRow?.track === tr && now-this.lastRow.time < 450);
            this.lastRow = twice ? null : {track:tr,time:now};
            if (!twice) return;
            if (!this._selectedFrameBox()) await this.loadFrame(tr.first_frame);
            if (this.selectedTrackId === tr.track_id) this._focusSelected();
          },
          onkeydown: (event) => {
            if (["Enter", " "].includes(event.key)) {
              event.preventDefault();
              event.stopPropagation();
              this._selectTrack(tr.track_id);
            }
          },
        },
        el("span", {class:"track-dot",style:"background:"+(tr.track_id===this.selectedTrackId ?
          "#ffd684" : "#"+trackColor(tr.track_id).toString(16).padStart(6,"0"))}),
        el(
          "div",
          { class: "track-main" },
          el("span", { class: "track-id-text tabular" }, trackName(tr)),
          el(
            "span",
            { class: "muted-text tabular" },
            `F${tr.first_frame}–F${tr.last_frame} · ${tr.keyframe_count} mốc`,
          ),
          badges.length > 0 ? el("div", { class: "badge-row" }, ...badges) : null,
        ),
        tr.open_issues > 0
          ? el("span", { class: "sev-blocker tabular" }, `!${tr.open_issues}`)
          : null,
      );
      const preview = this.frameData?.previews?.find(b=>b.track_id===tr.track_id);
      if (preview && !this.hiddenPreviews.has(tr.track_id)) {
        item.dataset.preview="true";
        item.querySelector(".track-main").append(el("small",{class:"track-preview"},"Preview từ F"+preview.source_anchors[0]));
      }
      listEl.appendChild(item);
    }
    const chosen=listEl.querySelector(".is-selected");
    if (chosen && listEl.clientHeight) chosen.scrollIntoView({block:"nearest",inline:"nearest"});
  }

  _renderSegmentsPanel() {
    const segs = this.segmentsData?.segments || [];
    const summary = this.segmentsData?.summary || {};
    const reids = this.segmentsData?.reid_candidates || [];
    const intermediates = this.segmentsData?.intermediate_proposals || [];
    const editable = this._isEditable();

    const tabCount = document.getElementById("segments-count");
    if (tabCount) tabCount.textContent = String(summary.unreviewed_segments ?? segs.length);
    const sumLabel = document.getElementById("segments-summary-label");
    if (sumLabel) sumLabel.textContent = `${summary.unreviewed_segments ?? 0} / ${segs.length}`;

    // Re-ID Candidates section
    const reidSection = document.getElementById("reid-section");
    const reidList = document.getElementById("reid-list");
    const reidCount = document.getElementById("reid-count");
    if (reidSection && reidList) {
      reidSection.hidden = reids.length === 0;
      if (reidCount) reidCount.textContent = String(reids.length);
      clearChildren(reidList);
      for (const c of reids) {
        reidList.appendChild(
          el(
            "li",
            {
              class: "qa-item",
              onclick: () => {
                this.selectedTrackId = c.track_id;
                this.loadFrame(c.frame_index);
              },
            },
            el(
              "div",
              { class: "qa-item-head" },
              el("span", { class: "sev-warning" }, `${c.track_id} ↔ ${c.target_track_id}`),
              el("span", { class: "tabular" }, `F${c.frame_index}`),
            ),
            el("span", { class: "muted-text" }, c.reason),
            editable
              ? el(
                  "div",
                  { class: "seg-actions-row" },
                  c.kind === "reentry_fragment"
                    ? el(
                        "button",
                        {
                          type: "button",
                          class: "btn btn-xs btn-primary",
                          onclick: (ev) => {
                            ev.stopPropagation();
                            this._runTrackOp({
                              op: "resolve_reid",
                              track_id: c.track_id,
                              target_track_id: c.target_track_id,
                              action: "merge",
                            });
                          },
                        },
                        "Merge",
                      )
                    : null,
                  el(
                    "button",
                    {
                      type: "button",
                      class: "btn btn-xs",
                      onclick: (ev) => {
                        ev.stopPropagation();
                        this._runTrackOp({
                          op: "resolve_reid",
                          track_id: c.track_id,
                          target_track_id: c.target_track_id,
                          action: "keep_separate",
                        });
                      },
                    },
                    "Keep Separate",
                  ),
                )
              : null,
          ),
        );
      }
    }

    // Intermediate proposals section
    const interSection = document.getElementById("intermediate-section");
    const interList = document.getElementById("intermediate-list");
    const interCount = document.getElementById("intermediate-count");
    if (interSection && interList) {
      interSection.hidden = intermediates.length === 0;
      if (interCount) interCount.textContent = String(intermediates.length);
      clearChildren(interList);
      for (const ip of intermediates) {
        interList.appendChild(
          el(
            "li",
            {
              class: "qa-item",
              onclick: () => {
                this.selectedTrackId = ip.track_id;
                this.loadFrame(ip.first_frame);
              },
            },
            el(
              "div",
              { class: "qa-item-head" },
              el("span", { class: "tabular" }, ip.track_id),
              el("span", { class: "tabular" }, `F${ip.first_frame}–F${ip.last_frame}`),
            ),
            el(
              "span",
              { class: "muted-text" },
              `${ip.nuscenes_category} · ${ip.box_count} frame(s) · ${formatElapsed(ip.elapsed_s)}`,
            ),
          ),
        );
      }
    }

    // Risk-ranked segments list
    const segList = document.getElementById("segment-list");
    if (!segList) return;
    clearChildren(segList);
    if (segs.length === 0) {
      segList.appendChild(el("li", { class: "qa-item muted-text" }, "No track segments yet."));
      return;
    }

    for (const seg of segs) {
      const riskVal = Number(seg.risk_score || 0);
      const sevClass = riskVal >= 0.6 ? "sev-error" : riskVal >= 0.35 ? "sev-warning" : "sev-info";
      const probText =
        seg.est_pass_prob_095 !== null && seg.est_pass_prob_095 !== undefined
          ? `P95 ${(seg.est_pass_prob_095 * 100).toFixed(0)}%`
          : seg.calibration_support || "uncalibrated";
      const jumpFrame = seg.suggested_review_frame ?? seg.start_frame;

      segList.appendChild(
        el(
          "li",
          {
            class: "qa-item",
            onclick: () => {
              this.selectedTrackId = seg.track_id;
              this.loadFrame(jumpFrame);
            },
          },
          el(
            "div",
            { class: "qa-item-head" },
            el("span", { class: "tabular" }, `${seg.track_id} · F${seg.start_frame}–F${seg.end_frame}`),
            el("span", { class: `${sevClass} tabular` }, `risk ${riskVal.toFixed(2)}`),
          ),
          el(
            "div",
            { class: "seg-meta-row tabular" },
            el("span", {}, `${seg.native_category}`),
            el("span", {}, `Δt ${Number(seg.span_s || 0).toFixed(1)}s · ${probText}`),
          ),
          el("div", { class: "badge-row" }, ...this._makeStatusBadges(seg)),
          seg.risk_reasons && seg.risk_reasons.length > 0
            ? el("span", { class: "muted-text" }, seg.risk_reasons.join(", "))
            : null,
          el(
            "div",
            { class: "seg-actions-row" },
            el(
              "button",
              {
                type: "button",
                class: "btn btn-xs",
                onclick: (ev) => {
                  ev.stopPropagation();
                  this.selectedTrackId = seg.track_id;
                  this.loadFrame(jumpFrame);
                },
              },
              `Review F${jumpFrame}`,
            ),
            editable && seg.needs_review && !seg.needs_categorization
              ? el(
                  "button",
                  {
                    type: "button",
                    class: "btn btn-xs btn-ok",
                    onclick: (ev) => {
                      ev.stopPropagation();
                      this._runTrackOp({
                        op: "accept_segment",
                        track_id: seg.track_id,
                        start_frame: seg.start_frame,
                        end_frame: seg.end_frame,
                      });
                    },
                  },
                  "Accept",
                )
              : null,
          ),
        ),
      );
    }
  }

  async _runBatchReview(preview) {
    if (!this.sceneData) return;
    const clsVal = document.getElementById("batch-filter-class")?.value || "all";
    const maxRiskRaw = Number(document.getElementById("batch-filter-max-risk")?.value);
    const payload = {
      preview: Boolean(preview),
      action: "approve",
      max_risk_score: Number.isFinite(maxRiskRaw) ? maxRiskRaw : 1.0,
    };
    if (clsVal !== "all") {
      payload.class_names = [clsVal];
    }
    if (!preview) {
      payload.base_revision = this.sceneData.scene.revision;
    }
    try {
      const res = await api.batchReviewSegments(this.sceneToken, payload);
      const boxEl = document.getElementById("batch-preview-box");
      if (preview) {
        if (boxEl) {
          boxEl.hidden = false;
          clearChildren(boxEl);
          boxEl.appendChild(
            el("strong", {}, `Preview: ${res.affected_box_count} draft box(es) in ${res.affected_track_ids.length} track(s)`),
          );
          boxEl.appendChild(
            el("span", {}, `Matched segments: ${res.matched_segment_ids.length} · Preserved anchors: ${res.preserved_keyframe_count}`),
          );
          if (res.affected_track_ids.length > 0) {
            boxEl.appendChild(
              el("span", { class: "muted-text" }, `Vật thể: ${res.affected_track_ids.slice(0, 8).join(", ")}${res.affected_track_ids.length > 8 ? "…" : ""}`),
            );
          }
          if (res.skipped_needs_categorization_count > 0) {
            boxEl.appendChild(
              el("span", { class: "sev-warning" }, `Skipped ${res.skipped_needs_categorization_count} box(es) needing class.`),
            );
          }
        }
      } else {
        if (boxEl) boxEl.hidden = true;
        showToast(
          `Batch approved ${res.affected_box_count} draft box(es) across ${res.affected_track_ids.length} track(s).`,
          "ok",
        );
        await this.reloadAll();
      }
    } catch (err) {
      this._handleApiError(err);
    }
  }

  _renderQaPanel() {
    const issues = this.sceneData?.issues || [];
    const warnings = this.qcData?.warnings || [];
    const openIssues = issues.filter((i) => i.status === "open");
    const pending = renderNotifications(this);
    document.getElementById("qa-count").textContent = String(openIssues.length + pending);
    document.getElementById("tab-qa").title = pending + " cảnh báo điểm · " + openIssues.length + " ghi chú · " + warnings.length + " nhận xét hình học";
    document.getElementById("qa-issues-count").textContent = `${openIssues.length} open`;
    document.getElementById("qc-warnings-count").textContent = String(warnings.length);

    const issueList = document.getElementById("qa-issue-list");
    clearChildren(issueList);
    if (issues.length === 0) {
      issueList.appendChild(el("li", { class: "qa-item muted-text" }, "Chưa có ghi chú kiểm tra."));
    } else {
      for (const iss of issues) {
        const btns = el(
          "div",
          { class: "prop-row" },
          iss.status === "open"
            ? el(
                "button",
                {
                  type: "button",
                  class: "btn btn-xs",
                  onclick: (ev) => {
                    ev.stopPropagation();
                    this._updateIssueStatus(iss.issue_id, "resolved");
                  },
                },
                "Resolve",
              )
            : el(
                "button",
                {
                  type: "button",
                  class: "btn btn-xs",
                  onclick: (ev) => {
                    ev.stopPropagation();
                    this._updateIssueStatus(iss.issue_id, "open");
                  },
                },
                "Reopen",
              ),
          iss.status === "open"
            ? el(
                "button",
                {
                  type: "button",
                  class: "btn btn-xs",
                  onclick: (ev) => {
                    ev.stopPropagation();
                    this._updateIssueStatus(iss.issue_id, "wontfix");
                  },
                },
                "Wontfix",
              )
            : el("span", { class: "muted-text" }, iss.status),
        );
        issueList.appendChild(
          el(
            "li",
            {
              class: "qa-item",
              onclick: () => {
                if (!this.allowNavigation()) return;
                if (iss.track_id) this.selectedTrackId = iss.track_id;
                this.loadFrame(iss.frame_index);
              },
            },
            el(
              "div",
              { class: "qa-item-head" },
              el("span", { class: `sev-${iss.severity}` }, `${iss.severity} · ${iss.issue_type}`),
              el("span", { class: "tabular" }, `F${iss.frame_index}`),
            ),
            el("span", {}, iss.comment),
            iss.track_id ? el("span", { class: "muted-text tabular" }, `Track: ${iss.track_id}`) : null,
            btns,
          ),
        );
      }
    }

    const warnList = document.getElementById("qc-warning-list");
    clearChildren(warnList);
    if (warnings.length === 0) {
      warnList.appendChild(el("li", { class: "qa-item muted-text" }, "Chưa phát hiện bất thường hình học."));
    } else {
      for (const w of warnings) {
        warnList.appendChild(
          el(
            "li",
            {
              class: "qa-item",
              onclick: () => {
                if (!this.allowNavigation()) return;
                if (w.track_id) this.selectedTrackId = w.track_id;
                this.loadFrame(w.frame_index);
              },
            },
            el(
              "div",
              { class: "qa-item-head" },
              el("span", { class: `sev-${w.severity}` }, `${w.severity} · ${w.code}`),
              el("span", { class: "tabular" }, `F${w.frame_index}`),
            ),
            el("span", {}, w.message),
            w.track_id ? el("span", {class: "muted-text"}, `Track ${w.track_id} · QC tự động`) : null,
          ),
        );
      }
    }
  }

  _renderSceneMetrics() {
    const elNode = document.getElementById("inspector-scene-metrics");
    if (!elNode || !this.sceneData) return;
    clearChildren(elNode);
    const m = this.sceneData.metrics;
    const rs = this.sceneData.review_summary || {};
    const rows = [
      `${m.total_boxes} hộp · ${rs.confirmed || 0} mốc · ${rs.reviewed_accepted || 0} đã duyệt · ${rs.unreviewed_draft || 0} nháp`,
      `${m.track_count} vật thể · ${rs.needs_categorization || 0} chưa có lớp · ${m.open_issues} lỗi`,
      `Độ dài cảnh ${formatElapsed(this.sceneData.elapsed_s)} · ${(this.sceneData.missing_sensor_frames || []).length} khung thiếu cảm biến`,
      "Chọn Đo phiên để ghi thời gian thao tác thực tế.",
    ];
    for (const line of rows) {
      elNode.appendChild(el("div", {}, line));
    }
  }

  _renderPrelabelButtons() {
    const editable = this._isEditable();
    const frameHasPre = Boolean(this.frameData?.boxes?.some((b) => b.source === "prelabel"));
    const sceneHasPre = (this.sceneData?.metrics?.prelabel_count || 0) > 0;
    const btnF = document.getElementById("btn-accept-frame-prelabels");
    const btnS = document.getElementById("btn-accept-scene-prelabels");
    if (btnF) btnF.hidden = !(editable && frameHasPre);
    if (btnS) btnS.hidden = !(editable && sceneHasPre);
  }

  _renderTimeline() {
    if (!this.sceneData || !this.frameData) return;
    const strip = document.getElementById("timeline-strip");
    clearChildren(strip);

    document.getElementById("timeline-frame-label").textContent =
      `F${this.frameIndex} / ${this.sceneData.scene.frame_count - 1}`;
    const elLabel = document.getElementById("timeline-elapsed-label");
    if (elLabel) {
      elLabel.textContent = `${formatElapsed(this.frameData.elapsed_s)} / ${formatElapsed(this.sceneData.elapsed_s)}`;
    }
    this._renderCounters();

    const sensorWarn = document.getElementById("timeline-sensor-warn");
    if (sensorWarn) {
      sensorWarn.hidden = this.frameData.sensor_available !== false;
    }

    // Build selected-track timeline markers (anchors, reviewed, drafts, absences, suggested review frames)
    const trajMap = new Map();
    const absentFrames = new Set();
    const suggestedFrames = new Set();
    const trackMetaPill = document.getElementById("timeline-track-meta");
    const selectedPreview = this._selectedFrameBox()?.source === "preview";
    const notices = new Set((this.sceneData.point_warnings || [])
      .filter(w => w.state !== "resolved" && (!this.selectedTrackId || this.selectedTrackId === w.track_id))
      .map(w => w.frame));

    if (trackMetaPill) trackMetaPill.hidden = true;
    if (this.selectedTrackId) {
      const pts = this.frameData.trajectories?.[this.selectedTrackId] || [];
      for (const p of pts) {
        trajMap.set(p.frame_index, p);
      }
      for (const ab of this.sceneData.absence_intervals || []) {
        if (ab.track_id === this.selectedTrackId) {
          for (let f = ab.start_frame; f <= ab.end_frame; f += 1) {
            absentFrames.add(f);
          }
        }
      }
      for (const seg of this.segmentsData?.segments || []) {
        if (seg.track_id === this.selectedTrackId && seg.suggested_review_frame !== null && seg.suggested_review_frame !== undefined) {
          suggestedFrames.add(seg.suggested_review_frame);
        }
      }
      const tr = this.sceneData.tracks.find((t) => t.track_id === this.selectedTrackId);
      if (trackMetaPill && tr) {
        trackMetaPill.textContent = `${trackName(tr)} · ${tr.keyframe_count} mốc`;
        trackMetaPill.hidden = false;
      }
    } else if (trackMetaPill) {
      trackMetaPill.hidden = true;
    }

    for (const fr of this.sceneData.frames) {
      const markers = el("div", { class: "frame-markers" });
      const pt = trajMap.get(fr.frame_index);
      const isAbsent = absentFrames.has(fr.frame_index);
      const isSuggested = suggestedFrames.has(fr.frame_index);
      const noSensor = fr.sensor_available === false;
      const isPreview = fr.frame_index === this.frameIndex && selectedPreview;

      const mark = (symbol, kind, text) => markers.appendChild(el("span", {
        class: `frame-glyph frame-${kind}`, title: text, "aria-hidden": "true",
      }, symbol));
      const sources = {
        keyframe: ["●", "keyframe", "Mốc đã xác nhận"],
        interpolated: ["▪", "interpolated", "Nội suy"],
        propagated: ["▫", "propagated", "Ngoại suy"],
        prelabel: ["▸", "prelabel", "Nhãn gợi ý"],
      };
      if (pt && sources[pt.source]) mark(...sources[pt.source]);
      if (isPreview) mark("◇", "preview", "Preview tạm · chưa lưu");
      if (pt?.review_state === "reviewed_accepted") mark("✓", "reviewed", "Đã duyệt");
      if (isAbsent) mark("×", "outside", "Vắng");
      if (isSuggested) mark("?", "review", "Có đề xuất kiểm tra");
      if (fr.open_issues > 0 || notices.has(fr.frame_index)) mark("!", "issue", "Có cảnh báo QC");

      const clsList = ["frame-cell"];
      if (fr.frame_index === this.frameIndex) clsList.push("is-active");
      if (isAbsent) clsList.push("is-absent");
      if (isSuggested) clsList.push("is-suggested-review");
      if (noSensor) clsList.push("is-no-sensor");

      const titleParts = [`F${fr.frame_index} (${formatElapsed(fr.elapsed_s)})`];
      if (pt && sources[pt.source]) titleParts.push(sources[pt.source][2]);
      if (isPreview) titleParts.push("Preview tạm · chưa lưu");
      if (this.selectedTrackId && !pt && !isPreview && !isAbsent) titleParts.push("Chưa gán nhãn");
      if (isAbsent) titleParts.push("Vắng");
      if (isSuggested) titleParts.push("Có đề xuất kiểm tra");
      if (noSensor) titleParts.push("Thiếu LiDAR");
      if (notices.has(fr.frame_index)) titleParts.push("Cảnh báo QC");

      const cell = el(
        "button",
        {
          type: "button",
          class: clsList.join(" "),
          title: titleParts.join(" · "),
          onclick: () => this.loadFrame(fr.frame_index),
        },
        el("span", {}, fr.frame_index),
        markers,
      );
      strip.appendChild(cell);
    }
  }

  _renderGuidance() {
    const box = this._selectedFrameBox();
    renderCamera(this, box);
    renderSections(this, box);
    let message = "Chọn một vật thể hoặc dùng Vẽ hộp để đặt mốc đầu tiên.";
    if (box && this.supportCount == null) {
      message = "Thiếu khung LiDAR. Kiểm tra ảnh và khung lân cận trước khi đặt mốc.";
    } else if (box && this.supportCount === 0) {
      message = "Không có điểm trong hộp. Xem ảnh và mở rộng góc LiDAR để kiểm tra vị trí.";
    } else if (box?.source === "preview") {
      message = "Hộp tạm theo vị trí cũ. Tìm xe trên ảnh, kéo hộp cho khớp rồi đặt mốc.";
    } else if (box?.source === "keyframe") {
      message = "Đã lưu mốc. Chọn khung tiếp theo trên thanh dưới. Với xe chạy, thử cách 2 khung.";
    } else if (box) {
      message = "Đối chiếu hộp nháp với ảnh và LiDAR. Chỉnh thử rồi bấm Đặt mốc để lưu.";
    }
    if (["todo","pre_labeled"].includes(this.sceneData.scene.status)) message = "Bấm Nhận cảnh để bắt đầu chỉnh nhãn.";
    else if (!this._isEditable()) message = "Cảnh đang ở chế độ xem. Kiểm tra từng vật thể trước khi duyệt.";
    const guide = document.getElementById("next-action");
    guide.textContent = this.draftDirty ? "Đang chỉnh thử. Bấm Đặt mốc để lưu hoặc Hoàn nguyên." : message;
    if (practiceSteps(this,guide,box)) return;
    const target = this.frameIndex + 2;
    if (this.supportCount && !this.draftDirty && this._isEditable() && box?.source === "keyframe" && target < this.sceneData.scene.frame_count) {
      guide.append(" ", el("button", {
        type: "button",
        onclick: () => this.loadFrame(target),
      }, "Kiểm tra F" + target));
    }
  }

  _renderInspector() {
    renderLifetime(this);
    renderSupport(this);
    const emptyEl = document.getElementById("inspector-empty");
    const activeEl = document.getElementById("inspector-active");
    const box = this._selectedFrameBox();
    const focusBtn = document.getElementById("btn-focus-box");
    if (focusBtn) focusBtn.disabled = !box;
    document.getElementById("lidar-focus").disabled = !box;
    document.getElementById("workspace-keyframe-actions").hidden = !box;
    document.getElementById("btn-end-track-here").hidden =
      !box || !this._isEditable() || this.frameIndex >= this.sceneData.scene.frame_count - 1;

    if (!box) {
      this._renderDraftStatus();
      emptyEl.hidden = false;
      activeEl.hidden = true;
      return;
    }
    emptyEl.hidden = true;
    activeEl.hidden = false;

    document.getElementById("insp-track-id").textContent = trackName(box);
    document.getElementById("insp-track-id").title = box.isNew ? "" : box.track_id;
    document.getElementById("track-more").hidden = !!box.isNew;
    document.getElementById("insp-source-tag").textContent =
      box.source === "prelabel" && box.score != null ? "Gợi ý " + box.score.toFixed(2) :
      ({interpolated:"Nội suy", propagated:"Dự đoán"})[box.source] || "";

    const badgeWrap = document.getElementById("insp-badges");
    if (badgeWrap) {
      clearChildren(badgeWrap);
      for (const b of this._makeStatusBadges(box)) {
        badgeWrap.appendChild(b);
      }
    }

    // Provenance metadata readout
    const provEl = document.getElementById("insp-provenance-meta");
    if (provEl) {
      clearChildren(provEl);
      const prov = box.provenance || {};
      provEl.appendChild(
        el("div", {}, `Provenance: ${prov.source_kind || box.source} · method: ${box.method_used}`),
      );
      if (box.detector_track_id) {
        provEl.appendChild(el("div", {}, `Detector track: ${box.detector_track_id}`));
      }
      if (box.source_anchors && box.source_anchors.length > 0) {
        provEl.appendChild(el("div", {}, `Anchors: ${box.source_anchors.map((a) => `F${a}`).join(", ")}`));
      }
    }

    this._populateInspectorFields(box);
    this._renderDraftStatus();
    const editable = this._isEditable();
    activeEl.querySelectorAll("input, select, button").forEach((ctrl) => {
      if (ctrl.id === "toggle-auto-interp-active" || ctrl.id === "select-curve-mode-active") return;
      ctrl.disabled = !editable;
    });
    const preview = box.source === "preview";
    for (const id of ["btn-delete-box", "btn-op-reject-box", "btn-prop-fwd", "btn-prop-back"]) {
      document.getElementById(id).hidden = preview;
    }
  }

  _populateInspectorFields(box) {
    const sel = document.getElementById("insp-class");
    const customWrap = document.getElementById("insp-custom-class-wrap");
    const customInput = document.getElementById("insp-custom-class-input");
    const targetCat = box.nuscenes_category || box.class_name;
    if (sel) {
      if ([...sel.options].some((o) => o.value === targetCat)) {
        sel.value = targetCat;
        if (customWrap) customWrap.hidden = true;
      } else {
        sel.value = CUSTOM_OPTION_VALUE;
        if (customWrap) customWrap.hidden = false;
        if (customInput) customInput.value = targetCat;
      }
    }
    const visSel = document.getElementById("insp-visibility");
    const visVal = box.visibility || "full";
    if (visSel) visSel.value = visVal;
    const visWarn = document.getElementById("insp-visibility-warn");
    if (visWarn) visWarn.hidden = visVal !== "unknown";

    const format = (value, digits) => String(Number(value.toFixed(Math.max(digits, 6))));
    document.getElementById("insp-x").value = format(box.center_lidar_xyz[0], 3);
    document.getElementById("insp-y").value = format(box.center_lidar_xyz[1], 3);
    document.getElementById("insp-z").value = format(box.center_lidar_xyz[2], 3);
    document.getElementById("insp-w").value = format(box.size_wlh[0], 3);
    document.getElementById("insp-l").value = format(box.size_wlh[1], 3);
    document.getElementById("insp-h").value = format(box.size_wlh[2], 3);
    document.getElementById("insp-yaw").value = format(box.yaw_lidar_deg, 2);
  }

  _renderDraftStatus() {
    document.getElementById("point-undo").disabled =
      this.savingBox || !this.sceneData?.undo_available || !this._isEditable();
    const status = document.getElementById("workspace-save-state");
    status.textContent = this.savingBox ? "Đang lưu…" : this.draftDirty ? "Chỉnh thử · chưa lưu" :
      this._selectedFrameBox()?.source === "preview" ? "Preview · chưa lưu" : localSaveStatus();
    status.dataset.dirty = String(this.draftDirty);
    document.getElementById("btn-cancel-draft").hidden = !this.draftDirty;
    document.getElementById("btn-confirm-keyframe").disabled = this.savingBox || !this._isEditable();
  }

  _clearDraft() {
    if (this.draftBox?.isNew && this.selectedTrackId === this.draftBox.track_id) this.selectedTrackId = null;
    this.draftBox = null;
    this.draftDirty = false;
  }

  cancelDraft() {
    if (this.savingBox) return;
    this._clearDraft();
    this._applyFrameDisplayFilters();
    this._renderTrackList();
    this._renderTimeline();
    this._renderInspector();
    this._renderDraftStatus();
  }

  allowNavigation() {
    if (this.savingBox) return false;
    if (!this.draftDirty) return true;
    if (!window.confirm("Bỏ thay đổi thử chưa lưu?")) return false;
    this.cancelDraft();
    return true;
  }

  _readDraftFields() {
    if (this.tool==="center") this.setTool("select");
    const box = this._selectedFrameBox();
    if (!box || !this._isEditable() || this.savingBox) return;
    this.stopPlay();
    this.draftDirty = true;
    const payload = this._inspectorBoxPayload(box, false);
    if (payload) this.draftBox = {
      ...box, center_lidar_xyz: payload.center_xyz, size_wlh: payload.size_wlh,
      yaw_lidar_deg: document.getElementById("insp-yaw").valueAsNumber,
      rotation_lidar_wxyz: payload.rotation_wxyz,
      nuscenes_category: payload.nuscenes_category, visibility: payload.visibility,
    };
    this._applyFrameDisplayFilters();
    if (this.draftBox) document.getElementById("insp-track-id").textContent = trackName(this.draftBox);
    this._renderDraftStatus();
  }

  _editDraftGeometry(box) {
    const original = this._selectedFrameBox();
    if (this.savingBox || box.frame_index !== this.frameIndex || box.track_id !== original?.track_id) return;
    this.stopPlay();
    this.draftDirty = true;
    this.draftBox = {
      ...box, center_lidar_xyz: [...box.center_lidar_xyz], size_wlh: [...box.size_wlh],
      rotation_lidar_wxyz: lidarRotationAtYaw(original, box.yaw_lidar_deg),
    };
    this._applyFrameDisplayFilters();
    this._populateInspectorFields(this.draftBox);
    this._renderDraftStatus();
  }

  async _confirmKeyframe() {
    const box = this._selectedFrameBox();
    if (!box || box.frame_index !== this.frameIndex || !this._isEditable() || this.savingBox) return;
    if (this.tool==="center") {
      showToast("Chọn tâm mới trên LiDAR hoặc nhấn Esc để hủy.","error");
      return;
    }
    if (this.supportCount == null && !window.confirm("Khung thiếu LiDAR. Bạn đã kiểm tra vị trí bằng camera?")) return;
    if (this.supportCount === 0 && !window.confirm("Không có điểm LiDAR trong hộp. Đã đối chiếu ảnh và khung lân cận để xác nhận vị trí?")) return;
    if (box.source === "preview" || this.draftDirty) {
      const payload = this._inspectorBoxPayload(box);
      if (payload) await this._commitBoxPayload(payload);
    } else {
      this.savingBox = true;
      this._renderDraftStatus();
      try {
        await this._runTrackOp({
          op: "confirm_keyframe", track_id: box.track_id, frame_index: this.frameIndex, auto_extrapolate: true,
        });
      } finally {
        this.savingBox = false;
        this._renderDraftStatus();
      }
    }
  }

  _inspectorBoxPayload(box, report = true) {
    let chosenCat = document.getElementById("insp-class").value;
    if (chosenCat === CUSTOM_OPTION_VALUE) {
      chosenCat = (document.getElementById("insp-custom-class-input")?.value || "").trim();
      if (!chosenCat) {
        if (report) showToast("Nhập tên lớp vật thể.", "error");
        return null;
      }
    }
    const visibility = document.getElementById("insp-visibility")?.value || "full";
    const [x, y, z, w, l, h, yaw] = ["x", "y", "z", "w", "l", "h", "yaw"]
      .map((field) => document.getElementById(`insp-${field}`).valueAsNumber);
    if (![x, y, z, w, l, h, yaw].every(Number.isFinite) || [w, l, h].some(v => v < 0.05 || v > 40)) {
      if (report) showToast("Nhập tọa độ và góc hợp lệ. Kích thước phải từ 0,05 đến 40 m.", "error");
      return null;
    }
    return {
      base_revision: this.sceneData.scene.revision,
      frame_index: this.frameIndex,
      track_id: box.isNew ? null : box.track_id,
      nuscenes_category: chosenCat,
      frame: "lidar",
      center_xyz: [x, y, z],
      size_wlh: [w, l, h],
      rotation_wxyz: lidarRotationAtYaw(box, yaw),
      visibility,
    };
  }

  _createDrawnBox(geometry, category) {
    if (!this.frameData || !category || !this._isEditable() || !this.allowNavigation()) return;
    this.setTool("select");
    if (this.classFilter !== "all" && this.classFilter !== category) {
      this.classFilter = "all";
      document.getElementById("class-filter-select").value = "all";
    }
    this.selectedTrackId = "draft-" + (crypto.randomUUID?.() || Date.now());
    this.draftDirty = true;
    this.draftBox = {
      ...geometry, isNew: true, frame_index: this.frameIndex, track_id: this.selectedTrackId,
      source: "preview", nuscenes_category: category, visibility: "full",
    };
    this._applyFrameDisplayFilters();
    this._switchLeftTab("tracks");
    this._renderInspector();
    this._renderTrackList();
    this._renderTimeline();
  }

  async _commitBoxPayload(payload) {
    if (this.savingBox) return null;
    this.stopPlay();
    this.savingBox = true;
    this._renderDraftStatus();
    try {
      const res = await api.upsertBox(this.sceneToken, { ...payload, auto_extrapolate: true });
      this.trial.event("keyframe", {track:res.box.track_id, edited:!!payload.track_id && this.draftDirty,
        previous_source:this._selectedFrameBox()?.source, revision:res.revision});
      this.selectedTrackId = res.box.track_id;
      this._clearDraft();
      await this.reloadAll();
      return res;
    } catch (err) {
      this._handleApiError(err);
      return null;
    } finally {
      this.savingBox = false;
      this._renderDraftStatus();
    }
  }

  async _deleteCurrentBox() {
    const box = this._selectedFrameBox();
    if (box?.isNew) return this.cancelDraft();
    if (!box || box.source === "preview" || !this.sceneData || !this.allowNavigation() || !window.confirm("Xóa hộp tại khung này?")) return;
    try {
      await api.deleteBox(
        this.sceneToken,
        this.frameIndex,
        box.track_id,
        this.sceneData.scene.revision,
      );
      await this.reloadAll();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _propagate(direction) {
    if (!this.selectedTrackId || !this.sceneData || !this._isEditable() || this._selectedFrameBox()?.source === "preview") return;
    const steps = Math.max(1, Math.min(20, Number(document.getElementById("prop-steps").value) || 2));
    await this._runTrackOp({
      op: "propagate",
      track_id: this.selectedTrackId,
      frame_index: this.frameIndex,
      direction,
      steps,
    });
  }

  async _runTrackOp(opPayload) {
    if (!this.sceneData || (opPayload.op !== "confirm_keyframe" && !this.allowNavigation())) return;
    try {
      const res = await api.applyTrackOp(this.sceneToken, {
        ...opPayload,
        base_revision: this.sceneData.scene.revision,
      });
      this.trial.event(opPayload.op==="confirm_keyframe" ? "keyframe" : "track_operation",
        {operation:opPayload.op, track:opPayload.track_id, revision:res.revision});
      if (opPayload.op === "discover_intermediate") {
        showToast(
          `Discovered ${res.discovered_boxes || 0} proposal(s) in ${(res.discovered_tracks || []).length} track(s).`,
          "ok",
        );
      } else {
        const label = ({confirm_keyframe:"Đã lưu mốc",accept_segment:"Đã duyệt nháp",
          mark_absence:"Đã lưu phạm vi",clear_absence:"Đã mở lại phạm vi",
          reject_box:"Đã bỏ hộp nháp",delete_track:"Đã xóa vật thể"})[opPayload.op] || "Đã cập nhật";
        showToast(label+" · "+opPayload.track_id, "ok");
      }
      await this.reloadAll();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _handleUndo() {
    if (!this.allowNavigation()) return;
    if (!this.sceneData || !this.sceneData.undo_available || !this._isEditable()) return;
    try {
      this.savingBox = true;
      this._renderDraftStatus();
      const res = await api.undo(this.sceneToken, this.sceneData.scene.revision);
      this.trial.event("undo", {revision:res.revision});
      showToast("Đã hoàn tác thay đổi gần nhất.", "ok");
      await this.reloadAll();
    } catch (err) {
      this._handleApiError(err);
    } finally {
      this.savingBox = false;
      this._renderDraftStatus();
    }
  }

  async _updateSettings(patch) {
    if (!this.sceneData) return;
    if (!this.allowNavigation()) {
      this._renderSceneChrome();
      return;
    }
    const recompute = "auto_interpolate" in patch || "curve_mode" in patch;
    if (recompute && this.sceneData.tracks.some(t => t.keyframe_count >= 2) &&
        !confirm("Đổi thiết lập cho cả cảnh? Các mốc được giữ nguyên. Dự đoán sẽ được tạo lại hoặc thu hồi, các hộp thay đổi cần duyệt lại.")) {
      this._renderSceneChrome();
      return;
    }
    try {
      await api.updateSceneSettings(this.sceneToken, {
        ...patch,
        base_revision: this.sceneData.scene.revision,
      });
      await this.reloadAll();
    } catch (err) {
      this._renderSceneChrome();
      this._handleApiError(err);
    }
  }

  async _executeWorkflow(action, reason = "") {
    if (!this.allowNavigation()) return;
    if (!this.sceneData) return;
    try {
      const res = await api.transitionWorkflow(this.sceneToken, {
        action,
        base_revision: this.sceneData.scene.revision,
        reason,
      });
      showToast(`Trạng thái mới · ${formatStatus(res.status)}`, "ok");
      await this.reloadAll();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _refreshQc(checkPoints) {
    if (!this.sceneToken) return;
    try {
      this.qcData = await api.runQc(this.sceneToken, checkPoints);
      this._renderQaPanel();
      if (checkPoints) {
        showToast(
          `Point-support QC finished (${this.qcData.summary.total} warning(s)).`,
          "info",
        );
      }
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _updateIssueStatus(issueId, status) {
    if (!this.allowNavigation()) return;
    if (!this.sceneData) return;
    try {
      await api.updateIssue(this.sceneToken, issueId, {
        status,
        base_revision: this.sceneData.scene.revision,
      });
      await this.reloadAll();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _endTrackHere() {
    if (!this._selectedFrameBox() || !this._isEditable() || !this.allowNavigation()) return;
    const track = this.sceneData.tracks.find(t => t.track_id === this.selectedTrackId);
    const end = this.sceneData.scene.frame_count - 1;
    if (!track || this.frameIndex >= end) return;
    const conflict = track.keyframe_frames.find(frame => frame > this.frameIndex);
    if (conflict !== undefined) {
      showToast(`Track còn mốc F${conflict}. Xử lý mốc đó trước khi kết thúc.`, "error");
      return;
    }
    if (!window.confirm(`Kết thúc ${track.track_id} tại F${this.frameIndex}? Hộp nháp phía sau sẽ bị thu hồi.`)) return;
    await this._runTrackOp({
      op: "mark_absence",
      track_id: track.track_id,
      start_frame: this.frameIndex + 1,
      end_frame: end,
      reason: "exited_scene",
    });
  }

  _openAbsenceModal() {
    if (!this.selectedTrackId || !this.sceneData) return;
    document.getElementById("absence-modal-title").textContent = `Mark Absence — ${this.selectedTrackId}`;
    document.getElementById("absence-start").value = String(this.frameIndex);
    document.getElementById("absence-end").value = String(
      Math.min(this.sceneData.scene.frame_count - 1, this.frameIndex + 1),
    );
    document.getElementById("absence-note").value = "";
    document.getElementById("dialog-absence")?.showModal();
  }

  _openReidModal() {
    if (!this.selectedTrackId || !this.sceneData) return;
    document.getElementById("reid-modal-title").textContent = `Resolve Re-ID — ${this.selectedTrackId}`;
    const sel = document.getElementById("reid-target-select");
    clearChildren(sel);
    const reids = (this.segmentsData?.reid_candidates || []).filter(
      (c) => c.track_id === this.selectedTrackId || c.target_track_id === this.selectedTrackId,
    );
    const added = new Set();
    for (const c of reids) {
      const partner = c.track_id === this.selectedTrackId ? c.target_track_id : c.track_id;
      if (!added.has(partner)) {
        sel.appendChild(el("option", { value: partner }, `${partner} [${c.kind}, ${c.distance_m}m]`));
        added.add(partner);
      }
    }
    for (const tr of this.sceneData.tracks) {
      if (tr.track_id !== this.selectedTrackId && !added.has(tr.track_id)) {
        sel.appendChild(
          el("option", { value: tr.track_id }, `${tr.track_id} (${tr.nuscenes_category}, F${tr.first_frame}–F${tr.last_frame})`),
        );
      }
    }
    document.getElementById("dialog-reid")?.showModal();
  }

  _openIssueModalWithPin(x, y) {
    this.pendingPin = x !== null && y !== null ? [Number(x.toFixed(2)), Number(y.toFixed(2))] : null;
    document.getElementById("issue-frame").value = String(this.frameIndex);
    document.getElementById("issue-track").value = this.selectedTrackId || "";
    document.getElementById("issue-comment").value = "";
    const pinInfo = document.getElementById("issue-pin-info");
    if (this.pendingPin) {
      pinInfo.hidden = false;
      pinInfo.textContent = `Pinned LiDAR XY: (${this.pendingPin[0]}, ${this.pendingPin[1]}) m`;
    } else {
      pinInfo.hidden = true;
    }
    document.getElementById("dialog-issue")?.showModal();
  }

  _openReasonModal(action, title, label) {
    this._reasonAction = action;
    document.getElementById("reason-title").textContent = title;
    document.getElementById("reason-label").textContent = label;
    document.getElementById("reason-input").value = "";
    document.getElementById("dialog-reason")?.showModal();
  }

  _openTrackModal(op) {
    if (!this.selectedTrackId || !this.sceneData) return;
    this._trackModalOp = op;
    document.getElementById("track-modal-title").textContent =
      op === "split" ? `Split ${this.selectedTrackId} at F${this.frameIndex}` : `Merge into ${this.selectedTrackId}`;
    document.getElementById("track-modal-split-wrap").hidden = op !== "split";
    document.getElementById("track-modal-merge-wrap").hidden = op !== "merge";
    if (op === "split") {
      document.getElementById("track-modal-new-id").value = "";
    } else {
      const sel = document.getElementById("track-modal-merge-select");
      clearChildren(sel);
      for (const tr of this.sceneData.tracks) {
        if (tr.track_id !== this.selectedTrackId) {
          sel.appendChild(
            el("option", { value: tr.track_id }, `${tr.track_id} (${formatCategoryShort(tr.nuscenes_category || tr.class_name)}, F${tr.first_frame}–F${tr.last_frame})`),
          );
        }
      }
    }
    document.getElementById("dialog-track-modal")?.showModal();
  }

  async _openAuditDialog() {
    if (!this.sceneToken) return;
    try {
      const res = await api.listEvents(this.sceneToken, 100);
      const list = document.getElementById("audit-event-list");
      clearChildren(list);
      for (const ev of res.events || []) {
        list.appendChild(
          el(
            "li",
            { class: "audit-row" },
            el("div", {}, el("strong", {}, ev.action), " · ", ev.summary),
            el("span", { class: "muted-text tabular" }, `rev ${ev.revision} · ${ev.actor} (${ev.role})`),
          ),
        );
      }
      document.getElementById("dialog-audit")?.showModal();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  async _openExportDialog() {
    if (!this.allowNavigation()) return;
    this.stopPlay();
    document.getElementById("dialog-export")?.showModal();
    await this._loadExportPreview();
  }

  async _loadExportPreview() {
    if (!this.sceneToken) return;
    try {
      const stamp = this.exportRequest = Symbol();
      this.lastExport = null;
      document.getElementById("export-json-code").textContent = "Đang kiểm tra dữ liệu…";
      document.getElementById("btn-export-download").disabled = true;
      document.getElementById("btn-export-copy").disabled = true;
      const result = await api.exportScene(this.sceneToken, this.exportFmt);
      if (stamp !== this.exportRequest) return;
      this.lastExport = result;
      this.trial.event("preflight", {format:this.exportFmt,sha256:result.sha256,ready:result.payload.coverage.ready_for_qa});
      renderCoverage(this,result.payload.coverage);
      document.getElementById("btn-export-download").disabled = false;
      document.getElementById("btn-export-copy").disabled = false;
      this._renderExportDialogPayload();
    } catch (err) {
      this._handleApiError(err);
    }
  }

  _renderExportDialogPayload() {
    if (!this.lastExport || !this.sceneData) return;
    document.getElementById("export-sha-label").textContent = `sha256: ${this.lastExport.sha256.slice(0, 16)}`;
    document.getElementById("export-json-code").textContent = JSON.stringify(
      this.lastExport.payload,
      null,
      2,
    );
    const canRelease =
      ["approved", "exported"].includes(this.sceneData.scene.status) &&
      ["reviewer", "admin"].includes(appState.role);
    document.getElementById("btn-export-release").hidden = !canRelease;
  }

  _resetCameras() {
    this.viewer3d?.reset();
    document.getElementById("lidar-preset").value = "perspective";
  }

  _showLidar() {
    if (this.largeCamera) document.getElementById("zoom-out").click();
    dispatchEvent(new Event("egoflow-show-lidar"));
  }

  _focusSelected() {
    const box = this._selectedFrameBox();
    if (!box) return;
    this._showLidar();
    if (this.lidarMode === "overview") {
      document.querySelector('[data-lidar-mode="annotation"]').click();
    }
    this.viewer3d?.focus(box);
  }

  _handleApiError(err) {
    if (err?.code === "revision_conflict") {
      document.getElementById("conflict-banner").hidden = false;
    }
    showToast(err?.message || "Operation failed.", "error");
  }
}
