import { reasons } from "./review.js";
const panel = document.getElementById("point-review");
let previous;
export function renderSupport(studio) {
  const track = studio.selectedTrackId;
  const scene = studio.sceneData?.scene;
  const rows = studio.sceneData?.interpolation_qc?.[track];
  panel.hidden = !Array.isArray(rows) || !rows.length || scene.scene_token !== studio.sceneToken;
  if (panel.hidden) {
    previous = null;
    return;
  }
  const active = rows.filter(row => row.state !== "resolved" && (row.reasons?.length || row.status !== "observed"));
  const alerts = active.length;
  const current = rows.find(row => row.frame === studio.frameIndex);
  const label = row => row.points == null ? "Thiếu LiDAR" : row.points + " điểm";
  panel.querySelector("summary").textContent = "QC nội suy · " + rows.length + " khung · " + alerts + " cần chú ý" +
    (current ? " · F" + current.frame + " có " + label(current) : "");
  if (previous !== rows) panel.open = true;
  previous = rows;
  const priority = active.find(row=>row.priority) || active[0];
  const focus = document.getElementById("priority-frame");
  focus.hidden = !priority;
  const inspect = async row => {
    if (studio.frameIndex !== row.frame || !studio.frameData) await studio.loadFrame(row.frame);
    if (studio.frameIndex === row.frame && studio.selectedTrackId === track) studio._focusSelected();
  };
  if (priority) {
    focus.textContent = "Xem F" + priority.frame + " · " + reasons(priority);
    focus.onclick = () => inspect(priority);
  }
  document.getElementById("point-rows").replaceChildren(...rows.map(row => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-sm";
    button.dataset.status = row.status;
    button.setAttribute("aria-current", String(row === current));
    button.textContent = "F" + row.frame + " · " + label(row) + (row.status === "low" ? " · Ít điểm" : "");
    if (row.state==="resolved") button.textContent += " · Đã xử lý";
    else if (row.reasons?.length) button.textContent += " •";
    button.onclick = () => inspect(row);
    return button;
  }));
  const undo = document.getElementById("point-undo");
  undo.onclick = () => studio._handleUndo();
  document.getElementById("point-export").onclick = () => {
    const snapshot = {scene:scene.scene_token, revision:scene.revision, track, rows};
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(snapshot,null,2)], {type:"application/json"}));
    link.download = "egoflow-qc-r" + scene.revision + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
}
