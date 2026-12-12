import {angles, readScene} from "./rgb-source.js";

const element = name => document.getElementById("rgb-" + name);
const slider = element("frame");
const play = element("play");
const file = element("file");
const status = element("status");
let frames;
let timer;
const cameras = Object.entries(angles).map(([key, label]) => {
  const button = document.createElement("button");
  button.type = "button";
  const image = document.createElement("img");
  image.alt = "Camera " + label;
  const caption = document.createElement("span");
  caption.textContent = label;
  button.append(image, caption);
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => {
    const zoom = button.getAttribute("aria-pressed") === "false";
    button.setAttribute("aria-pressed", String(zoom));
    for (const camera of cameras) camera.button.hidden = zoom && camera.button !== button;
  };
  image.onerror = () => { stop(); status.textContent = "Không đọc được ảnh. Hãy kiểm tra lại tệp ZIP."; };
  element("grid").append(button);
  return {key, button, image};
});

function stop() {
  clearInterval(timer);
  timer = null;
  play.textContent = "Phát";
}

function show(index) {
  slider.value = index;
  for (const {key, image} of cameras) {
    if (image.src) URL.revokeObjectURL(image.src);
    image.src = URL.createObjectURL(frames[key][index].image);
  }
  element("time").textContent = "F" + index + " / F40";
  element("prev").disabled = index === 0;
  element("next").disabled = index === 40;
  if (index === 40) stop();
}

element("open").onclick = () => file.click();
file.onchange = async () => {
  if (!file.files.length) return;
  stop();
  element("open").disabled = true;
  status.textContent = "Đang kiểm tra 6 camera…";
  try {
    frames = await readScene(file.files[0]);
    show(0);
    status.textContent = "";
    element("player").hidden = false;
    element("open").textContent = "Đổi tệp ZIP";
    document.getElementById("rgb").scrollIntoView();
  } catch {
    status.textContent = "Cần bản ZIP RGB-0916 gốc có đủ 246 ảnh. Hãy chọn lại tệp chưa giải nén.";
  } finally {
    file.value = "";
    element("open").disabled = false;
  }
};
slider.oninput = () => { stop(); show(Number(slider.value)); };
element("prev").onclick = () => { stop(); show(Number(slider.value) - 1); };
element("next").onclick = () => { stop(); show(Number(slider.value) + 1); };
play.onclick = () => {
  if (timer) return stop();
  if (slider.value === "40") show(0);
  play.textContent = "Dừng";
  timer = setInterval(() => show(Number(slider.value) + 1), 500);
};
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
