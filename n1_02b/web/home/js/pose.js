const select = document.querySelector("#pose-case");
const note = document.querySelector("#pose-note");
const names = {static:"Xe tải gần đứng yên",long_gap:"Hai mốc cách xa",turn:"Rẽ",speed_change:"Đổi tốc độ",occlusion:"Che khuất",vru:"Người và xe hai bánh",correction:"Đoạn cần chỉnh mốc"};
const modes = ["Tuyến tính · LiDAR", "Tuyến tính · ego pose", "Hermite tự động · ego pose"];
const format = new Intl.NumberFormat("vi-VN", {maximumFractionDigits:4});
try {
  const response = await fetch("/home/pose.json");
  if (!response.ok) throw Error();
  const results = await response.json();
  results.forEach((row,index) => select.add(new Option(names[row.case], index, false, row.case === "turn")));
  select.onchange = () => {
    const row = results[select.value];
    const scale = Math.max(...row.error, 0.001);
    document.querySelector("#pose-bars").replaceChildren(...modes.map((mode,index) => {
      const item = document.createElement("div");
      item.className = "gap-row";
      const title = document.createElement("span");
      title.textContent = mode;
      const value = document.createElement("strong");
      value.textContent = format.format(row.error[index]) + " m · IoU " + format.format(row.iou[index]);
      const bar = document.createElement("div");
      bar.style.setProperty("--share", row.error[index] / scale * 100 + "%");
      item.append(title,value,bar);
      return item;
    }));
    note.textContent = row.frames + " khung · Thanh ngắn hơn biểu thị sai số tâm nhỏ hơn. " +
      (row.method === "linear" ? "Hermite tự động quay về tuyến tính ở đoạn này." : "Đoạn này dùng đường cong Hermite.");
  };
  select.disabled = false;
  select.onchange();
} catch {
  note.textContent = "Chưa tải được số liệu so sánh.";
}
