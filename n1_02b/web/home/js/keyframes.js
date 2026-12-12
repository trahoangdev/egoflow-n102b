const controls = document.querySelector("#keyframes .gap-controls");
const count = document.querySelector("#gap-count");
const chart = document.querySelector("#gap-chart");
const note = document.querySelector("#gap-note");
const number = new Intl.NumberFormat("vi-VN");
const percent = new Intl.NumberFormat("vi-VN", {style: "percent", maximumFractionDigits: 1});

function render(groups) {
  const filters = Array.from(controls.querySelectorAll("select"), select => select.value);
  const totals = {excluded: 0, failed: 0};
  for (const group of groups) {
    if (!filters.every((value, index) => !value || value === group[index])) continue;
    for (const [key, amount] of Object.entries(group[3])) {
      totals[key] = (totals[key] || 0) + amount;
    }
  }
  const atLeast = gap => Object.entries(totals).reduce((sum, [key, amount]) =>
    Number(key) >= gap ? sum + amount : sum, 0);
  const eligible = atLeast(2) + totals.failed;
  chart.replaceChildren();
  note.textContent = `${number.format(totals.failed)} track không có cặp đạt · ${number.format(totals.excluded)} track bị loại vì thiếu dữ liệu.`;
  if (!eligible) {
    count.textContent = "Không có track đủ điều kiện. Hãy đổi bộ lọc.";
    return;
  }
  count.textContent = `Số track có cặp đạt trong ${number.format(eligible)} track đủ điều kiện`;
  const delta = 100 * (atLeast(2) - atLeast(4)) / eligible;
  note.textContent = "Từ ≥ 2 lên ≥ 4 khung, tỷ lệ giảm " + delta.toLocaleString("vi-VN", {maximumFractionDigits:1}) +
    " điểm phần trăm. Cả hai dùng cùng mẫu số, kể cả track quá ngắn cho khoảng 4. " + note.textContent;
  for (const gap of [2, 4, 8, 12]) {
    const passing = atLeast(gap);
    const row = document.createElement("div");
    row.className = "gap-row";
    const label = document.createElement("span");
    label.textContent = `Cách ≥ ${gap} khung`;
    const value = document.createElement("strong");
    value.textContent = `${number.format(passing)} · ${percent.format(passing / eligible)}`;
    const bar = document.createElement("div");
    bar.style.setProperty("--share", passing / eligible * 100 + "%");
    row.append(label, value, bar);
    chart.append(row);
  }
}

try {
  const response = await fetch("/home/keyframes.json");
  if (!response.ok) throw new Error("Missing keyframe summary");
  const groups = await response.json();
  render(groups);
  controls.addEventListener("change", () => render(groups));
  controls.hidden = false;
} catch {
  count.textContent = "Chưa tải được dữ liệu nội suy. Hãy tải lại trang.";
}
