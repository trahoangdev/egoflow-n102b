import { mountVf9ScrollHero } from "./vf9_scroll_hero.js";
import { initEditorialChapterReveal } from "./vf9_editorial_v4.js";

const motion = matchMedia("(prefers-reduced-motion: reduce)");
let hero;

function startHero() {
  if (hero || motion.matches) return;
  delete document.body.dataset.staticHero;
  try {
    hero = mountVf9ScrollHero({heroVariant: "v4"});
  } catch {
    stopHero();
    document.getElementById("hero-3d-fallback").hidden = false;
  }
}

function stopHero() {
  hero?.destroy();
  hero = undefined;
  document.body.dataset.staticHero = "true";
}

startHero();
addEventListener("pageshow", startHero);
addEventListener("pagehide", stopHero);
motion.addEventListener("change", () => motion.matches ? stopHero() : startHero());
initEditorialChapterReveal();

const format = new Intl.NumberFormat("vi-VN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
try {
  const response = await fetch("/home/paired-f4.json");
  if (!response.ok) throw new Error("Benchmark summary unavailable");
  const data = await response.json();
  for (const [index, row] of [...document.querySelectorAll(".result-bar")].entries()) {
    row.querySelector("strong").textContent = format.format(data.medians[index]) + " m";
    row.querySelector("meter").value = data.medians[index];
  }
  document.getElementById("benchmark-counts").textContent =
    `${data.windows} cửa sổ · ${data.tracks} track · ${data.scenes} cảnh nuScenes mini`;
  document.getElementById("benchmark-coverage").textContent = `${data.scored} cửa sổ có đối chứng F4.`;
  document.getElementById("benchmark-outcomes").textContent =
    `${data.outcomes[0]} tốt hơn · ${data.outcomes[1]} xấu hơn · ${data.outcomes[2]} hòa. ${data.large} ca vẫn lệch ít nhất 2 m.`;
  for (const {window, baseline, f2} of data.examples) {
    document.querySelector(`[data-example="${window}"]`).textContent =
      `${format.format(baseline)} → ${format.format(f2)} m`;
  }
  document.getElementById("benchmark-results").hidden = false;
  document.getElementById("benchmark-status").hidden = true;
} catch {
  document.getElementById("benchmark-status").textContent = "Chưa tải được số liệu đối chứng.";
}
