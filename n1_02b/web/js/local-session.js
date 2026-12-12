/* A local archive never travels through the HTTP adapter. File handles, point
 * clouds and images live only in the worker/tab. Persist annotation commands
 * against the sensor index, never the zip or image bytes. */
export const localMode = new URLSearchParams(location.search).get("source") === "local";
let worker, seq = 0, journal, key, busy = false, lostStorage = false;
const pending = new Map();
export let dataset = null;
const byId = id => document.getElementById(id);

function send(payload) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, {resolve, reject});
    worker.postMessage({id, ...payload});
  });
}

function createWorker() {
  worker?.terminate();
  worker = new Worker(new URL("./sensor-worker.js", import.meta.url));
  worker.onmessage = ({data}) => {
    if (data.progress) {
      byId("source-state").textContent = data.progress;
      return;
    }
    const task = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) task?.reject(new Error(data.error));
    else task?.resolve(data.result);
  };
  worker.onerror = () => {
    for (const task of pending.values()) task.reject(new Error("Lỗi bộ đọc cục bộ. Hãy mở lại ZIP."));
    pending.clear();
  };
}

export function sourceNamespace() {
  if (localMode) return key;
  if (new URLSearchParams(location.search).get("example")==="practice") return "egoflow-practice-v1";
  return new URLSearchParams(location.search).get("example") === "turn" ? "egoflow-turn-v1" : "egoflow-1212-v1";
}

export function resetProgress() {
  const scope = sourceNamespace();
  const group = localMode ? "mọi cảnh trong ZIP đang mở" : "phiên mô phỏng này";
  if (!scope || !confirm("Xóa tiến độ của " + group + " trên trình duyệt? Hãy tải bản nháp trước khi đặt lại.")) return;
  (localMode ? localStorage : sessionStorage).removeItem(scope);
  sessionStorage.removeItem(scope + ":position");
  // Restart a guided example at its initial frame. Changing just the hash
  // before a reload can race the old scene's leave/position handler.
  if (localMode || !["practice","turn"].includes(new URLSearchParams(location.search).get("example"))) {
    history.replaceState(null, "", location.pathname + location.search + "#/");
  }
  location.reload();
}

export async function chooseDataset() {
  if (!localMode) return;
  const info = byId("source-state"), load = byId("local-zip");
  const panel = byId("source-picker");
  panel.hidden = false;
  byId("view-queue").hidden = true;
  const handle = async file => {
    if (busy || !file) return;
    if (file.size > 550*1024*1024 || !file.name.toLowerCase().endsWith(".zip")) {
      info.textContent = "Vui lòng chọn ZIP gốc của nhóm, dưới 550 MB.";
      return;
    }
    busy = true;
    load.disabled = true;
    panel.setAttribute("aria-busy","true");
    info.textContent = "Đang chuẩn bị bộ đọc…";
    try {
      createWorker();
      dataset = await send({file});
      key = "egoflow-local-1-" + dataset.kind + "-" + dataset.fingerprint;
      journal = JSON.parse(localStorage.getItem(key) || "[]");
      if (journal.length) {
        info.textContent = "Đang khôi phục " + journal.length + " thao tác đã lưu…";
        for (const command of journal) {
          const res = await send({command});
          if (res.status !== 200) throw Error("Phiên lưu không tương thích. Hãy tải nhật ký trước khi đặt lại.");
        }
      }
      const team = dataset.kind === "team", benchmark = dataset.kind==="benchmark";
      byId("queue-title").textContent = team ? "Hai cảnh thật · Tám ca thực hành" :
        benchmark ? "Năm cảnh thật · 203 khung" : "Bãi đỗ xe · scene-0916";
      byId("queue-hint").textContent = "Đang xử lý trên thiết bị · Để tiếp tục sau khi đóng tab, mở lại cùng ZIP trên trình duyệt này.";
      byId("open-source").textContent = "Về cảnh mô phỏng";
      byId("open-source").href = "/studio.html#/";
      byId("quick-rgb").hidden = true;
      byId("practice-demo").hidden=true;
      byId("turn-demo").href = "#/scenes/" + (team ? "research-03" : Object.keys(dataset.cases)[0]);
      byId("turn-demo").textContent = team ? "Xem xe vào cua · F8 → F23" :
        benchmark ? "Mở scene-0553 · 41 khung" : "Bắt đầu gán nhãn · 41 khung";
      document.querySelector(".practice-steps").hidden = true;
      document.querySelector("#tasks .page-subtitle").textContent = team ?
        "Các ca 01–08 dùng mốc mẫu từ nhãn tham chiếu. Chọn cảnh trống để đo thao tác từ đầu." :
        benchmark ? "Chọn cảnh theo mã bài và bấm Đo phiên trước khi vẽ. Studio chỉ đọc cảm biến, không đọc nhãn tham chiếu." :
        "Chọn lớp và vẽ hộp đầu tiên trên LiDAR, sau đó kiểm tra ảnh của sáu camera.";
      document.body.dataset.source = "local";
      const target = location.hash.match(/^#\/scenes\/([^/?#]+)/)?.[1];
      if (target && !Object.hasOwn(dataset.cases,target)) history.replaceState(null,"","#/");
      panel.hidden = true;
      return true;
    } catch (error) {
      info.textContent = error.message;
      if (key && journal?.length) byId("source-recover").hidden = false;
      worker?.terminate();
      load.value = "";
    } finally {
      load.disabled = false;
      panel.removeAttribute("aria-busy");
      busy = false;
    }
  };
  return new Promise(resolve => {
    const open = async file => { if (await handle(file)) resolve(); };
    load.onchange = () => open(load.files[0]);
    byId("choose-zip").onclick = () => load.click();
    panel.ondragover = event => { event.preventDefault(); };
    panel.ondrop = event => { event.preventDefault(); open(event.dataTransfer.files[0]); };
    byId("source-reset").onclick = resetProgress;
    byId("source-backup").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(journal)],{type:"application/json"}));
      a.download = "egoflow-recovery.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href),1000);
    };
  });
}

export function localSaveStatus() {
  if (lostStorage) return "Chưa lưu trên máy · hãy xuất JSON";
  return localMode ? "Đã lưu trên máy" : "Đã lưu trong tab";
}

export async function localRequest(method,path,body,signal) {
  if (!worker || !localMode) throw Error("Hãy mở ZIP trước khi chọn cảnh.");
  const write = method !== "GET";
  if (write && busy) throw Error("Đang lưu thao tác trước.");
  const command = [method,path,body ?? {}];
  if (write) busy = true;
  try {
    signal?.throwIfAborted();
    const result = await send({command});
    if (write && result.status === 200 && !(path.endsWith("/segments/batch-review") && body?.preview !== false)) {
      journal.push(command);
      try {
        localStorage.setItem(key,JSON.stringify(journal));
        lostStorage = false;
      } catch (_) {
        lostStorage = true;
      }
    }
    signal?.throwIfAborted();
    return result;
  } finally {
    if (write) busy = false;
  }
}
