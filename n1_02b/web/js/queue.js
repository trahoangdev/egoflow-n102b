/* Task Queue view controller (#/). */

import { api } from "./api.js";
import { appState, clearChildren, el, formatStatus, showToast } from "./state.js";

export class QueueController {
  constructor(onNavigateScene) {
    this.onNavigateScene = onNavigateScene;
    this.filters = { status: "all", batch_id: "all", q: "" };
    this.scenes = [];
    this.batches = [];
    this._searchTimer = null;
    this._bindEvents();
  }

  _bindEvents() {
    const statusGroup = document.getElementById("status-filter-group");
    statusGroup?.addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-status]");
      if (!btn) return;
      this.filters.status = btn.dataset.status || "all";
      statusGroup.querySelectorAll("button").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
      });
      this.refresh();
    });

    document.getElementById("filter-batch")?.addEventListener("change", (ev) => {
      this.filters.batch_id = ev.target.value || "all";
      this.refresh();
    });

    document.getElementById("filter-search")?.addEventListener("input", (ev) => {
      const q = ev.target.value || "";
      window.clearTimeout(this._searchTimer);
      this._searchTimer = window.setTimeout(() => {
        this.filters.q = q;
        this.refresh();
      }, 180);
    });

    const loadSample = async () => {
      try {
        const res = await api.ingestSample(false);
        const ing = res.ingest?.ingested?.length || 0;
        const pre = res.prelabels?.imported || 0;
        showToast(
          ing > 0
            ? `Loaded ${ing} sample scene(s) and ${pre} pre-labels.`
            : "Sample batch already loaded.",
          "ok",
        );
        await this.refresh();
      } catch (err) {
        showToast(err.message, "error");
      }
    };

    document.getElementById("btn-load-sample")?.addEventListener("click", loadSample);
    document.getElementById("btn-empty-sample")?.addEventListener("click", loadSample);

    document.getElementById("btn-open-ingest")?.addEventListener("click", () => {
      document.getElementById("dialog-ingest")?.showModal();
    });

    document.getElementById("form-ingest")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const dataroot = document.getElementById("ingest-dataroot").value.trim();
      const version = document.getElementById("ingest-version").value.trim() || "v1.0-mini";
      const batchName = document.getElementById("ingest-batch-name").value.trim() || null;
      if (!dataroot) return;
      try {
        const res = await api.ingestNuScenes({
          dataroot,
          version,
          batch_name: batchName,
        });
        document.getElementById("dialog-ingest")?.close();
        showToast(
          `Ingested ${res.ingested.length} scene(s), skipped ${res.skipped.length}.`,
          "ok",
        );
        await this.refresh();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    document.getElementById("btn-open-prelabels-batch")?.addEventListener("click", () => {
      const sel = document.getElementById("prelabels-scene");
      if (sel) {
        clearChildren(sel);
        sel.appendChild(el("option", { value: "" }, "Auto-match from JSON"));
        for (const sc of this.scenes) {
          sel.appendChild(el("option", { value: sc.scene_token }, sc.name));
        }
      }
      document.getElementById("dialog-prelabels")?.showModal();
    });

    document.getElementById("form-prelabels")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const fileInput = document.getElementById("prelabels-file");
      const file = fileInput?.files?.[0];
      if (!file) return;
      const targetScene = document.getElementById("prelabels-scene").value || null;
      const mode = document.getElementById("prelabels-mode").value || "merge";
      const minScore = Number(document.getElementById("prelabels-min-score").value || "0");
      try {
        const text = await file.text();
        const parsed = JSON.parse(text);
        const res = await api.importPrelabels(targetScene, {
          prelabels: parsed,
          mode,
          min_score: minScore,
        });
        document.getElementById("dialog-prelabels")?.close();
        showToast(`Imported ${res.imported} pre-label box(es).`, "ok");
        await this.refresh();
      } catch (err) {
        showToast(err.message || "Failed to import pre-labels.", "error");
      }
    });
  }

  async refresh() {
    try {
      const data = await api.listScenes(this.filters);
      this.scenes = data.scenes || [];
      this.batches = data.batches || [];
      this._renderBatches();
      this._renderSummary();
      this._renderTable();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  _renderBatches() {
    const sel = document.getElementById("filter-batch");
    if (!sel) return;
    const prev = this.filters.batch_id;
    clearChildren(sel);
    sel.appendChild(el("option", { value: "all" }, "Tất cả các lô"));
    for (const b of this.batches) {
      sel.appendChild(
        el("option", { value: b.batch_id }, `${b.name} (${b.done_count}/${b.scene_count})`),
      );
    }
    sel.value = [...sel.options].some((o) => o.value === prev) ? prev : "all";
  }

  _renderSummary() {
    const strip = document.getElementById("queue-summary");
    if (!strip) return;
    clearChildren(strip);
    const counts = {
      total: this.scenes.length,
      pre_labeled: 0,
      in_labeling: 0,
      in_qa: 0,
      rework: 0,
      done: 0,
      open_issues: 0,
    };
    for (const sc of this.scenes) {
      if (sc.status === "pre_labeled") counts.pre_labeled += 1;
      else if (sc.status === "in_labeling") counts.in_labeling += 1;
      else if (sc.status === "in_qa") counts.in_qa += 1;
      else if (sc.status === "rework") counts.rework += 1;
      else if (sc.status === "approved" || sc.status === "exported") counts.done += 1;
      counts.open_issues += sc.open_issues || 0;
    }

    const cells = [
      ["Scenes", counts.total],
      ["Pre-labeled", counts.pre_labeled],
      ["In labeling", counts.in_labeling],
      ["In QA", counts.in_qa],
      ["Rework", counts.rework],
      ["Approved / Exported", counts.done],
      ["Open issues", counts.open_issues],
    ];
    for (const [label, val] of cells) {
      strip.appendChild(
        el(
          "div",
          { class: "summary-cell" },
          el("span", { class: "summary-label" }, label),
          el("strong", { class: "summary-val tabular" }, val),
        ),
      );
    }
  }

  _renderTable() {
    const emptyEl = document.getElementById("queue-empty");
    const tableWrap = document.getElementById("queue-table-wrap");
    const tbody = document.getElementById("queue-tbody");
    if (!tbody) return;
    clearChildren(tbody);

    const hasNoData =
      this.scenes.length === 0 &&
      this.filters.status === "all" &&
      this.filters.batch_id === "all" &&
      !this.filters.q;

    if (emptyEl && tableWrap) {
      emptyEl.hidden = !hasNoData;
      tableWrap.hidden = hasNoData;
    }
    if (hasNoData) return;

    if (this.scenes.length === 0) {
      tbody.appendChild(
        el(
          "tr",
          {},
          el("td", { colspan: "9", class: "muted-text" }, "Không có cảnh phù hợp. Hãy đổi bộ lọc hoặc từ khóa."),
        ),
      );
      return;
    }

    for (const sc of this.scenes) {
      const canClaim = ["todo", "pre_labeled", "rework"].includes(sc.status);
      const ctaLabel =
        sc.status === "in_qa" && ["reviewer", "admin"].includes(appState.role)
          ? "Review QA"
          : canClaim && appState.role === "labeler"
            ? "Bắt đầu"
            : "Mở";

      const actionBtn = el(
        "button",
        {
          type: "button",
          class: canClaim || sc.status === "in_qa" ? "btn btn-xs btn-primary" : "btn btn-xs",
          onclick: async () => {
            if (canClaim && appState.role === "labeler") {
              try {
                await api.transitionWorkflow(sc.scene_token, {
                  action: "claim",
                  base_revision: sc.revision,
                });
              } catch (err) {
                showToast(err.message, "error");
              }
            }
            this.onNavigateScene(sc.scene_token);
          },
        },
        ctaLabel,
      );

      const practice = {
        "sample-urban-intersection": ["Giao lộ đô thị", "Nên thử trước · Kiểm tra hộp gợi ý"],
        "sample-arterial-cruise": ["Đường trục chính", "Thực hành vẽ hộp mới"],
        "sample-parking-lot": ["Bãi đỗ xe", "Theo dõi vật thể khi xe cảm biến đổi hướng"],
      }[sc.name];
      const tr = el(
        "tr",
        {class: sc.name === "sample-urban-intersection" ? "recommended-scene" : ""},
        el(
          "td",
          {},
          el(
            "button",
            {
              type: "button",
              class: "scene-name-btn",
              onclick: () => this.onNavigateScene(sc.scene_token),
            },
            practice?.[0] || sc.name,
          ),
          el("span", { class: "scene-desc-sub" },
            practice?.[1] || sc.description || sc.scene_token),
        ),
        el("td", {}, sc.batch_name || sc.batch_id),
        el("td", {}, el("span", { class: "status-pill", dataset: { status: sc.status } }, formatStatus(sc.status))),
        el("td", { class: "tabular" }, sc.frame_count),
        el("td", { class: "tabular" }, `${sc.track_count} / ${sc.box_count}`),
        el("td", { class: "tabular" }, sc.prelabel_count),
        el(
          "td",
          { class: "tabular" },
          sc.open_issues > 0
            ? el(
                "span",
                { class: sc.open_blockers > 0 ? "sev-blocker" : "sev-minor" },
                `${sc.open_issues}${sc.open_blockers > 0 ? ` (${sc.open_blockers} blocker)` : ""}`,
              )
            : "0",
        ),
        el("td", {}, sc.assignee || "Chưa nhận"),
        el("td", {}, actionBtn),
      );
      tbody.appendChild(tr);
    }
  }
}
