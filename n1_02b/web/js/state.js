/* Shared client state, all-23 native taxonomy helpers, formatting helpers, and safe DOM builder. */

const STORAGE_KEY = "n1_02b_studio_prefs_v1";

function loadPrefs() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch (_e) {
    return {};
  }
}

function savePrefs(prefs) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch (_e) {
    // Ignore storage quota / private mode failures
  }
}

const initialPrefs = loadPrefs();

export const appState = {
  actor: initialPrefs.actor || "labeler-1",
  role: initialPrefs.role || "labeler",
  theme: initialPrefs.theme === "dark" ? "dark" : "light",
  viewMode: "3d",
  taxonomy: null,
  classByName: new Map(),
  nativeByName: new Map(),
};

export function updatePrefs(patch) {
  Object.assign(appState, patch);
  savePrefs({
    actor: appState.actor,
    role: appState.role,
    theme: appState.theme,
    viewMode: appState.viewMode,
  });
}

export function setTaxonomy(taxonomy) {
  appState.taxonomy = taxonomy;
  appState.classByName.clear();
  appState.nativeByName.clear();
  for (const cls of taxonomy?.classes || []) {
    appState.classByName.set(cls.name, cls);
    if (cls.nuscenes_category) {
      appState.nativeByName.set(cls.nuscenes_category, cls);
    }
  }
  for (const nat of taxonomy?.native_categories || []) {
    const key = nat.nuscenes_category || nat.name;
    if (key) {
      appState.nativeByName.set(key, nat);
    }
  }
}

export function getClassSpec(catOrClass) {
  if (!catOrClass) return null;
  return (
    appState.nativeByName.get(catOrClass) ||
    appState.classByName.get(catOrClass) ||
    null
  );
}

export function getClassColor(catOrClass) {
  if (catOrClass === "proposal.class_agnostic") return "#e879f9";
  const spec = getClassSpec(catOrClass);
  if (spec?.color) return spec.color;
  if (String(catOrClass || "").startsWith("custom.")) return "#38bdf8";
  return "#94a3b8";
}

export function getClassDefaultSize(catOrClass) {
  const spec = getClassSpec(catOrClass);
  return spec?.default_size_wlh || [1.92, 4.62, 1.72];
}

export function formatCategoryShort(catOrClass) {
  const s = String(catOrClass || "");
  const spec = getClassSpec(s);
  if (spec?.label) return spec.label;
  if (s === "proposal.class_agnostic") return "Class-Agnostic Proposal";
  if (s === "pedestrian") return "Pedestrian (Coarse)";
  if (s === "bus") return "Bus (Coarse)";
  return s;
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") {
      node.className = String(v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        if (dv !== undefined && dv !== null) {
          node.dataset[dk] = String(dv);
        }
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

const STATUS_LABELS = {
  todo: "Chưa làm",
  pre_labeled: "Có nhãn gợi ý",
  in_labeling: "Đang gán nhãn",
  in_qa: "Chờ kiểm tra",
  rework: "Cần sửa",
  approved: "Đã duyệt",
  exported: "Đã xuất",
};

export function formatStatus(status) {
  return STATUS_LABELS[status] || status;
}

export function formatDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m === 0) return `${rem}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  if (h === 0) return `${m}m ${rem}s`;
  return `${h}h ${remM}m`;
}

export function formatElapsed(seconds) {
  const v = Number(seconds);
  if (!Number.isFinite(v)) return "+0.0s";
  return `+${v.toFixed(1)}s`;
}

export function showToast(message, kind = "info") {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const item = el("div", { class: "toast", dataset: { kind } }, message);
  if (region.lastElementChild?.textContent===message) region.lastElementChild.remove();
  while (region.children.length>=2) region.firstElementChild.remove();
  region.appendChild(item);
  window.setTimeout(() => {
    item.remove();
  }, 3600);
}

// Use the persistent ID, independent of list order, reloading and deleted siblings.
export function trackName(track) {
  const category = track.nuscenes_category || track.class_name;
  const label = category === "proposal.class_agnostic" ? "Chưa phân lớp" : formatCategoryShort(category);
  if (track.isNew || !track.track_id) return label + " · mới";
  const id = track.track_id;
  const number = id.match(/^(?:car|truck|bicycle|bus|pedestrian|motorcycle)-(\d+)$/i);
  const suffix = number ? "#" + number[1] : id.length <= 13 ? id : id.slice(0,5) + "…" + id.slice(-5);
  return label + " " + suffix;
}
