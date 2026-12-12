// Training only. Known positions of the synthetic white car at two *user chosen*
// anchors, never supplied to the interpolation routine or to a real scene.
import { el } from "./state.js";
import { jumpTo } from "./review.js";

const example = new URLSearchParams(location.search).get("example");
const target = "car-001";
const positions = {
  4:[14.01167486413161,-1.2545872449999766,-0.98],
  15:[16.22895513696504,-4.544037643161248,-0.98]
};

export function practiceSteps(studio,guide,box) {
  if (example!=="practice" || studio.sceneToken!=="sample-scene-0002" ||
      !studio.frameData?.frame.simulated || !studio._isEditable()) return false;
  const track=studio.sceneData.tracks.find(t=>t.track_id===target);
  if (!track || studio.selectedTrackId!==target || !track.keyframe_frames.includes(0)) return false;
  const keys=track.keyframe_frames, frame=studio.frameIndex;
  const stage=(title,text)=>{
    guide.replaceChildren(el("strong",{class:"walk-title"},"Thực hành · "+title),text,el("br",{}));
  };
  const action=(text,handler,name)=>guide.append(el("button",{type:"button",class:"walk-btn",dataset:{step:name},onclick:handler},text));
  const jump=(i,text)=>action(text,()=>jumpTo(studio,target,i),"frame"+i);
  const offer=i=>{
    if (!box) return;
    action("Điền vị trí mẫu F"+i,()=>{
      studio._editDraftGeometry({...box,center_lidar_xyz:positions[i],yaw_lidar_deg:0});
      studio._focusSelected();
    },"place"+i);
  };
  if (studio.draftDirty) {
    stage("Đối chiếu ảnh","Kiểm tra xe trắng trên camera trước và LiDAR. Bấm K để lưu mốc đã chỉnh.");
    action("Hủy chỉnh thử",()=>studio.cancelDraft(),"cancel");
  } else if (!keys.includes(4)) {
    if (frame===4) {
      stage("02 / 05 · Chỉnh Preview","Xe đã đi tiếp. Hộp tạm giữ vị trí cũ trong hệ thế giới. Dùng C để đặt tâm hoặc thử vị trí mẫu.");
      offer(4);
    } else {
      stage("01 / 05 · Một mốc","Xe trắng phía trước có mốc tại F0. Nhảy đến F4 để xem hộp tạm bù chuyển động của xe gắn LiDAR.");
      jump(4,"Đến F4");
    }
  } else if (!keys.includes(15)) {
    if (frame===15) {
      stage("04 / 05 · Mốc cuối","Kiểm tra xe trắng trên ảnh trước. Chỉnh tâm bằng C hoặc điền vị trí mẫu, rồi bấm K.");
      offer(15);
    } else if (frame===12) {
      stage("03 / 05 · Ngoài giới hạn","Ở F12 chỉ có Preview từ F4. Hệ thống chưa ghi nhãn F9–F12.");
      jump(15,"Kiểm tra F15");
    } else if (frame===8) {
      stage("03 / 05 · Ngoại suy","F8 là khung dự đoán cuối vì hai mốc F0 và F4 cách nhau 4 bước.");
      jump(12,"So sánh F12");
    } else {
      stage("03 / 05 · Hai mốc","F1–F3 là nội suy. F5–F8 là ngoại suy. Xem giới hạn dự đoán trên dòng thời gian.");
      jump(8,"Xem F8");
      jump(12,"Xem F12");
    }
  } else {
    const warnings=studio.sceneData.point_warnings.filter(w=>w.track_id===target && w.state!=="resolved");
    const rows=studio.sceneData.point_support[target] || [];
    const drafts=rows.filter(row=>row.review==="unreviewed_draft");
    stage("05 / 05 · Rà soát",warnings.length || drafts.length ?
      warnings.length+" cảnh báo còn mở, "+drafts.length+" nháp cần duyệt. Xem từng hộp trước khi duyệt. Xử lý QC là thao tác riêng." :
      "Đã rà soát vật thể. Kiểm tra độ đầy đủ và tải JSON.");
    if (warnings.length) action("Mở QC",()=>{
      studio._switchLeftTab("qa");
      jumpTo(studio,target,warnings[0].frame);
    },"qc");
    if (drafts.length) jump(drafts[0].frame,"Xem nháp F"+drafts[0].frame);
    action("Kiểm tra file",()=>studio._openExportDialog(),"export");
  }
  return true;
}
