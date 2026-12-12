/* Local-only: no API requests. Read the selected zip lazily via WORKERFS. */
let python, dataset;
async function start(file) {
  const indexURL = new URL("/engine/", self.location.origin).href;
  const progress = message => self.postMessage({progress:message});
  progress("Đang mở Python và SQLite trong trình duyệt…");
  importScripts(indexURL + "pyodide.js");
  const core = fetch(indexURL + "studio-core.zip").then(response => {
    if (!response.ok) throw Error("Thiếu bộ đọc dữ liệu");
    return response.arrayBuffer();
  });
  python = await loadPyodide({indexURL});
  await python.loadPackage("sqlite3");
  python.unpackArchive(await core, "zip");
  const fs = python.FS;
  fs.mkdir("/input");
  fs.mount(fs.filesystems.WORKERFS, {blobs:[{name:"data.zip", data:file}]}, "/input");
  progress("Đang kiểm tra metadata, LiDAR và các mốc mẫu…");
  dataset = python.runPython(`
import json
from local_scene import LocalDataset
studio_data = LocalDataset("/input/data.zip", "/work")
studio_data
`);
  return JSON.parse(python.runPython("json.dumps(dict(kind=studio_data.kind, cases=studio_data.cases, fingerprint=studio_data.fingerprint))"));
}

function copyBytes(data) {
  if (!data) return null;
  if (data instanceof Uint8Array) return data;
  try { return data.toJs(); } finally { data.destroy(); }
}

function dispatch(command) {
  const [method, path] = command;
  const frame = method === "GET" && path.match(/^\/api\/scenes\/([^/]+)\/frames\/(\d+)(?:\?|$)/);
  const query = frame ? [method, path + (path.includes("?") ? "&" : "?") + "include_points=0", {}] : command;
  const [status, body] = JSON.parse(dataset.request(JSON.stringify(query)));
  if (frame && status === 200) {
    const token = decodeURIComponent(frame[1]);
    const index = Number(frame[2]);
    const lidar = copyBytes(dataset.lidar(token, index));
    if (lidar) {
      const view = new DataView(lidar.buffer, lidar.byteOffset, lidar.byteLength);
      for (let i=0; i<view.byteLength; i+=20) {
        const point = [view.getFloat32(i,true), view.getFloat32(i+4,true), view.getFloat32(i+8,true)];
        if (point.every(Number.isFinite)) body.points_xyz.push(point);
      }
    }
    const images = {};
    for (const channel of body.frame.camera_channels) {
      const image = copyBytes(dataset.image(token, index, channel));
      if (image) images[channel] = new Blob([image], {type:"image/jpeg"});
    }
    body.frame.images = images;
  }
  return {status, body};
}

self.onmessage = async ({data:{id,file,command}}) => {
  try {
    const result = file ? await start(file) : dispatch(command);
    self.postMessage({id,result});
  } catch (error) {
    console.error("EgoFlow local", error.message);
    self.postMessage({id, error:file ?
      "Không mở được gói. Hãy chọn ZIP gốc TEAM, Dev-RGB-0916 hoặc N1-02B_benchmark và kiểm tra kết nối khi tải bộ đọc." :
      "Không đọc được dữ liệu trong phiên này."});
  }
};
