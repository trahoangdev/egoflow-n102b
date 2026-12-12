const select = document.querySelector("#motion-case");
const panel = document.querySelector("#motion-results");
const labels = {turn:"Xe rẽ",speed_change:"Đổi tốc độ",static:"Gần đứng yên",long_gap:"Đoạn dài",
  correction:"Đoạn cần chỉnh",occlusion:"Che khuất",vru:"Người và xe hai bánh"};
const fmt = n => n.toLocaleString("vi-VN", {maximumFractionDigits:3});
async function read(file) {
  const res = await fetch("/home/" + file + ".json");
  if (!res.ok) throw Error();
  return res.json();
}
try {
  const [cases, short] = await Promise.all([read("midpoint"),read("stride")]);
  for (const row of cases) select.add(new Option(labels[row.case],row.case,false,row.case === "turn"));
  select.onchange = () => {
    const {anchors,original:a,midpoint:b} = cases.find(c => c.case === select.value);
    const {windows,comparisons:[extra,base]} = short.find(c => c.case === select.value);
    const intro = document.createElement("p");
    intro.textContent = "F" + anchors[0] + " → F" + anchors[2] + " · Thêm F" + anchors[1] + " · Chấm " + a.n + " khung";
    const table = document.createElement("table");
    for (const cells of [["Chỉ số","2 mốc","3 mốc"],["Lệch tâm",fmt(a.error_m)+" m",fmt(b.error_m)+" m"],
      ["IoU 3D",fmt(a.iou),fmt(b.iou)],["Khung đạt",a.passed+"/"+a.n,b.passed+"/"+b.n]]) {
      const row = table.insertRow();
      cells.forEach((text,i) => {
        const cell = document.createElement(!i || !row.rowIndex ? "th" : "td");
        cell.textContent = text;
        row.append(cell);
      });
    }
    const detail = document.createElement("p");
    detail.textContent = "Trên " + windows + " đoạn F0–F4 chồng lấn, số lượt đạt ở F1 và F3 là " +
      base.passed + "/" + base.n + " khi dùng hai đầu và " + extra.passed + "/" + extra.n +
      " khi thêm F2. Một khung có thể được chấm nhiều lần.";
    panel.replaceChildren(intro,table,detail);
  };
  select.disabled = false;
  select.onchange();
} catch {
  panel.textContent = "Không tải được kết quả. Hãy tải lại trang.";
}
