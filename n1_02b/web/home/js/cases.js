const id=s=>document.getElementById("case-"+s);
const group=id("group"), mode=id("mode"), result=id("results");
const labels={overall:"Tất cả tình huống", static_moving_ego:"Đứng yên, xe thu di chuyển",
  steady_motion:"Chuyển động đều", fast_yaw:"Đổi hướng nhanh",acceleration:"Tăng tốc",
  braking:"Phanh",turn_and_speed_change:"Rẽ và đổi tốc độ",point_drop:"Số điểm giảm mạnh"};
const fmt=n=>n.toLocaleString("vi-VN",{maximumFractionDigits:3});
const el=(tag,text="",cls="")=>{
  const node=document.createElement(tag);
  node.textContent=text;
  if (cls) node.className=cls;
  return node;
};
const stat=(row)=>row.scores.studio.pass_count+"/"+row.n;
function meter(label,row) {
  const track=el("section","","case-meter");
  const header=el("div");
  header.append(el("span",label),el("b",stat(row)+" đạt"));
  const rail=el("i"), fill=el("em");
  fill.style.width=(100*row.scores.studio.pass_count/row.n)+"%";
  rail.append(fill);
  track.append(header,rail);
  return track;
}
function render(results) {
  const paired=mode.value==="paired", future=mode.value==="forward1";
  const data=paired ? ["paired_gap2","paired_gap4"] : [mode.value];
  const rows=data.map(key=>group.value==="overall" ? results[key].overall : results[key].groups[group.value]);
  const names=paired ? ["Cách 2 khung","Cách 4 khung"] : [future ? "Dự đoán F+1" : "Nội suy"];
  result.replaceChildren();
  if (rows.some(r=>!r?.n)) {
    result.textContent="Không đủ dữ liệu cho lựa chọn này.";
    id("note").textContent="";
    return;
  }
  rows.forEach((r,i)=>result.append(meter(names[i],r)));
  const table=el("table");
  table.setAttribute("aria-label","Độ khớp hình học trung bình");
  const metrics=[["IoU 3D","iou_3d",""],["IoU nhìn từ trên","bev_iou",""],["Lệch tâm","center_m"," m"],["Lệch hướng","yaw_deg","°"]];
  const head=table.insertRow();
  for(const text of ["Trung bình",...names])head.append(el("th",text));
  for (const [label,key,unit] of metrics) {
    const tr=table.insertRow();
    tr.append(el("th",label));
    for (const row of rows) tr.append(el("td",fmt(row.scores.studio[key])+unit));
  }
  result.append(table);
  const details=rows.map(({all_alerts:q},i)=>names[i]+" · "+(q.tp+q.fp)+" cảnh báo, "+q.fp+" cảnh báo trên hộp đạt, "+q.fn+" hộp lỗi bị bỏ sót.");
  result.append(el("p",details.join(" "),"case-qc"));
  id("note").textContent=future?
    "Dự đoán từ hai khung liền trước. Đã loại trường hợp thiếu mốc. Cảnh báo chỉ giúp ưu tiên kiểm tra.":
    "QC gồm cả số điểm và rủi ro chuyển động. Khung được cảnh báo vẫn có thể đạt. Số mẫu của từng nhóm nhỏ.";
}
try {
  const r=await fetch("/home/edgecases.json");
  if (!r.ok) throw Error();
  const {results}=await r.json();
  for(const [key,label] of Object.entries(labels)) group.add(new Option(label,key));
  group.disabled=false;
  const short=results.paired_gap2.overall, long=results.paired_gap4.overall;
  id("takeaway").textContent="Cùng "+short.n+" mục tiêu, "+stat(short)+" đạt khi hai mốc cách 2 khung. Khi cách 4 khung, còn "+stat(long)+" đạt. Với xe phanh hoặc đổi hướng, hãy kiểm tra thêm mốc giữa.";
  mode.onchange=group.onchange=()=>render(results);
  render(results);
} catch {
  id("takeaway").textContent="Chưa tải được dữ liệu. Hãy mở bảng tổng hợp bên dưới.";
  group.disabled=mode.disabled=true;
}
