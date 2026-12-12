/* Application bootstrap, hash router, theme & operator session controls. */

import { api } from "./api.js";
import { chooseDataset, resetProgress, dataset } from "./local-session.js";
import { QueueController } from "./queue.js";
import { appState, setTaxonomy, showToast, updatePrefs } from "./state.js";
import { StudioController } from "./studio.js";

function applyTheme(theme) {
  document.body.dataset.theme = theme;
  const btn = document.getElementById("btn-theme-toggle");
  if (btn) {
    btn.textContent = theme === "light" ? "Giao diện tối" : "Giao diện sáng";
    btn.setAttribute("aria-pressed", String(theme === "light"));
  }
}

function wireDialogDismissal() {
  document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.closest("dialog")?.close();
    });
  });
  document.querySelectorAll("dialog.modal").forEach((dlg) => {
    dlg.addEventListener("click", (ev) => {
      if (ev.target === dlg) dlg.close();
    });
  });
}

async function bootstrap() {
  applyTheme(appState.theme);
  for (const grip of document.querySelectorAll(".grip")) {
    const side = grip.dataset.side;
    const panel = document.getElementById("workspace-sidebar");
    grip.onpointerdown = event => {
      if (event.button !== 0) return;
      grip.setPointerCapture(event.pointerId);
      const initial = panel.offsetWidth;
      grip.onpointermove = move => {
        const dx = (move.clientX-event.clientX)*(side === "left" ? 1 : -1);
        const width = Math.max(side === "left" ? 195 : 245, Math.min(innerWidth*0.33, initial+dx));
        grip.parentElement.style.setProperty("--"+side,width+"px");
      };
      grip.onlostpointercapture = () => { grip.onpointermove = null; };
    };
  }
  wireDialogDismissal();
  await chooseDataset();
  document.getElementById("reset-progress").onclick = resetProgress;

  const actorInput = document.getElementById("input-actor");
  const roleSelect = document.getElementById("select-role");
  if (actorInput) {
    actorInput.value = appState.actor;
    actorInput.addEventListener("change", () => {
      updatePrefs({ actor: actorInput.value.trim() || "operator" });
    });
  }
  if (roleSelect) {
    roleSelect.value = appState.role;
    roleSelect.addEventListener("change", () => {
      updatePrefs({ role: roleSelect.value });
      if (window.location.hash.startsWith("#/scenes/")) {
        if (studio.allowNavigation()) studio.reloadAll();
      } else {
        queue.refresh();
      }
    });
  }

  document.getElementById("btn-theme-toggle")?.addEventListener("click", () => {
    const next = appState.theme === "light" ? "dark" : "light";
    updatePrefs({ theme: next });
    applyTheme(next);
  });

  document.getElementById("btn-shortcuts")?.addEventListener("click", () => {
    document.getElementById("dialog-shortcuts")?.showModal();
  });

  try {
    const tax = await api.getTaxonomy();
    setTaxonomy(tax);
  } catch (err) {
    showToast(`Failed to load taxonomy: ${err.message}`, "error");
  }

  const queue = new QueueController((sceneToken) => {
    window.location.hash = `#/scenes/${encodeURIComponent(sceneToken)}`;
  });
  const studio = new StudioController();

  const viewQueueEl = document.getElementById("view-queue");
  const viewStudioEl = document.getElementById("view-studio");

  let activeHash = "";
  async function handleRoute() {
    const hash = window.location.hash || "#/";
    if (hash === activeHash) return;
    if (activeHash.startsWith("#/scenes/") && !studio.allowNavigation()) {
      history.replaceState(null, "", activeHash);
      return;
    }
    activeHash = hash;
    const match = hash.match(/^#\/scenes\/([^/?#]+)/);
    const editor = Boolean(match);
    document.body.dataset.route = editor ? "studio" : "queue";
    document.getElementById("workspace-frame-nav").hidden = !editor;
    document.getElementById("workspace-save-state").hidden = !editor;
    viewQueueEl.hidden = editor;
    viewStudioEl.hidden = !editor;
    if (match) {
      await studio.enter(decodeURIComponent(match[1]));
      if (studio.resumed && studio.sceneToken===match[1] && studio._selectedFrameBox()) studio._focusSelected();
      const preset = dataset?.cases?.[match[1]];
      if (preset?.anchors.length && studio.sceneData && studio.sceneToken === match[1] && !studio.resumed) {
        const first = studio.sceneData.tracks.find(t => t.keyframe_count);
        if (first) {
          studio._selectTrack(first.track_id);
          const rows = studio.sceneData.interpolation_qc[first.track_id] || [];
          const index = (rows.find(row => row.priority) || rows[0])?.frame ?? first.keyframe_frames[0];
          await studio.loadFrame(index);
          studio._focusSelected();
        }
      }
      if (!studio.resumed && match[1] === "sample-scene-0001" && new URLSearchParams(location.search).get("example") === "turn"
          && studio.sceneToken === match[1] && studio.sceneData?.interpolation_qc?.["car-turn-02"]) {
        const rows = studio.sceneData.interpolation_qc["car-turn-02"];
        studio._selectTrack("car-turn-02");
        await studio.loadFrame((rows.find(row => row.priority) || rows[0])?.frame ?? 9);
        studio._focusSelected();
      }
    } else {
      studio.leave();
      await queue.refresh();
    }
  }

  window.addEventListener("hashchange", handleRoute);
  await handleRoute();
}

bootstrap();
