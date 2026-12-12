// Isolate the guided example from any existing annotation session.
const guided = typeof location !== "undefined" && new URLSearchParams(location.search).get("example") === "turn";
const practice = typeof location !== "undefined" && new URLSearchParams(location.search).get("example")==="practice";
const key = practice ? "egoflow-practice-v1" : guided ? "egoflow-turn-v1" : "egoflow-1212-v1";
const path = "/api/scenes/sample-scene-0001";
const endpoint = (frame_index, center_xyz, yaw_deg, base_revision) =>
  ["POST", path + "/boxes", {frame_index, center_xyz, yaw_deg, base_revision,
    track_id:"car-turn-02", class_name:"car", frame:"global", size_wlh:[1.9,4.55,1.7]}];
const initial = guided ? [
  ["POST", path + "/workflow", {action:"claim", base_revision:2}],
  endpoint(0,[30,-6,.86],0,3), endpoint(19,[46,10,.86],90,4)
] : practice ? [
  ["POST","/api/scenes/sample-scene-0002/workflow",{action:"claim",base_revision:1}],
  ["POST","/api/scenes/sample-scene-0002/boxes",{base_revision:2,frame_index:0,
    track_id:"car-001",class_name:"car",frame:"global",center_xyz:[14,-.2,.86],
    size_wlh:[1.92,4.62,1.72],yaw_deg:0,attributes:{demo_seed:true}}]
] : [];
let history = JSON.parse(sessionStorage.getItem(key) ?? "null") ?? initial;
let writing = false;

export async function demoRequest(method, path, body, signal) {
  const write = method !== "GET";
  if (write && writing) throw new Error("Đang lưu thao tác trước.");
  const command = [method, path, body ?? {}];
  const envelope = JSON.stringify({ history, command });
  if (write && new Blob([envelope]).size > 58000) {
    throw new Error("Phiên thử đã đầy. Hãy xuất nháp và mở tab mới.");
  }
  if (write) writing = true;
  try {
    const response = await fetch("/api/studio", {
      method: "POST", signal, headers: {"Content-Type": "application/json"}, body: envelope,
    });
    if (write && response.ok && !(path.endsWith("/segments/batch-review") && body?.preview !== false)) {
      const next = [...history, command];
      sessionStorage.setItem(key, JSON.stringify(next));
      history = next;
    }
    return response;
  } finally {
    if (write) writing = false;
  }
}
