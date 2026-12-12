import { api } from "./api.js";
import { el, showToast } from "./state.js";
const byId = id => document.getElementById(id);
const states = {unread:"Chưa đọc", acknowledged:"Đã tiếp nhận", resolved:"Đã xử lý"};
const sources = {keyframe:"Mốc", interpolated:"Nội suy", propagated:"Ngoại suy"};
export const reasons = row => row.reasons.map(code => ({
  low:"Ít điểm", missing:"Thiếu LiDAR", drop:"Giảm từ " + row.previous_points + " điểm",
  moving_gap:"Mốc cách xa", speed_change:"Tốc độ thay đổi", turn:"Đổi hướng " + row.yaw_delta_deg + "°"
})[code] || code).join(" · ");

export async function jumpTo(studio, track, frame) {
  if (!studio.allowNavigation()) return;
  studio.stopPlay();
  studio.classFilter = "all";
  byId("class-filter-select").value = "all";
  byId("track-filter-input").value = "";
  studio.hiddenPreviews?.delete(track);
  studio.selectedTrackId = track;
  await studio.loadFrame(frame);
  if (studio.frameIndex === frame && studio.selectedTrackId === track && studio.frameData) studio._focusSelected();
}

async function decide(studio, row, state) {
  if (studio.savingBox || studio.draftDirty) {
    showToast("Lưu hoặc hoàn nguyên thay đổi trước khi xử lý QC.", "error");
    return;
  }
  const current = studio.sceneData.scene;
  studio.stopPlay();
  studio.savingBox = true;
  studio._renderDraftStatus();
  try {
    await api.reviewWarning(studio.sceneToken,{base_revision:current.revision, state,
      warning_id:row.warning_id, client_time_ms:Date.now()});
    studio.trial.response(row,state);
    await studio.reloadAll();
    showToast(states[state] + " · " + row.track_id + " · F" + row.frame, "ok");
  } catch (error) {
    studio._handleApiError(error);
  } finally {
    studio.savingBox = false;
    studio._renderDraftStatus();
  }
}

export function renderNotifications(studio) {
  const notices = studio.sceneData?.point_warnings || [];
  const active = notices.filter(row=>row.state !== "resolved");
  const list = byId("notice-list");
  byId("notice-head").textContent = active.length + " cần xem · " + (notices.length-active.length) + " đã xử lý";
  const all = byId("notice-all");
  all.onchange = () => renderNotifications(studio);
  const visible = all.checked ? notices : active;
  list.replaceChildren(...visible.map(row=>{
    const current = row.frame === studio.frameIndex && row.track_id === studio.selectedTrackId;
    const item = el("li",{class:"notice",dataset:{state:row.state,frame:row.frame,track:row.track_id,current:String(current)}});
    item.append(el("button",{type:"button",class:"notice-jump",onclick:()=>{
        studio.trial.event("qc_jump",{warning_id:row.warning_id,frame:row.frame,track:row.track_id});
        jumpTo(studio,row.track_id,row.frame);
      }},
      el("strong",{}, "F" + row.frame + " · " + row.track_id + " · " + (row.points == null ? "Thiếu LiDAR" : row.points+" điểm")),
      el("span",{},reasons(row)),
      el("small",{},sources[row.source]+" · "+states[row.state])));
    if (studio._isEditable()) {
      const actions = el("div",{class:"notice-actions"});
      const add = (state,text) => actions.append(el("button",{type:"button",dataset:{decision:state},
        onclick:()=>decide(studio,row,state)},text));
      if (row.state === "unread") add("acknowledged","Tiếp nhận");
      if (row.state !== "resolved") add("resolved","Đã xử lý");
      else add("unread","Mở lại");
      item.append(actions);
    }
    return item;
  }));
  if (!visible.length) list.append(el("li",{class:"qa-item muted-text"},"Không có cảnh báo điểm cần xem. Vẫn cần kiểm tra hình học."));
  return active.length;
}

export function renderLifetime(studio) {
  const host = byId("track-lifetime");
  const track = studio.sceneData?.tracks?.find(t=>t.track_id === studio.selectedTrackId);
  host.hidden = !track;
  host.replaceChildren();
  if (!track) return;
  const frame = studio.frameIndex;
  const box = studio._selectedFrameBox();
  const id = track.track_id;
  const add = (label, action, cls="") => host.append(el("button",{type:"button",class:"btn btn-xs "+cls,onclick:action},label));
  host.append(el("strong",{},id + (track.end_frame == null ? "" : " · Kết thúc F"+track.end_frame)));
  if (track.keyframe_frames.length) {
    host.append(el("span",{class:"muted-text"},"Mốc"));
    for (const f of track.keyframe_frames) add("F"+f,()=>studio.loadFrame(f),f===frame?"current":"");
  }
  const preview = studio.frameData?.previews?.some(b=>b.track_id===id);
  if (preview) {
    const hidden = studio.hiddenPreviews.has(id);
    add(hidden ? "Hiện Preview" : "Ẩn Preview",()=>{
      if (!studio.allowNavigation()) return;
      if (hidden) studio.hiddenPreviews.delete(id);
      else studio.hiddenPreviews.add(id);
      studio._applyFrameDisplayFilters();
      studio._renderTrackList();
      studio._renderInspector();
      studio._renderTimeline();
    },"toggle-preview");
  }
  if (!studio._isEditable() || !studio.frameData) return;
  if (box) add("Đặt tâm (C)",()=>studio.setTool("center"),"place-center");
  if (box && (box.source==="interpolated" || box.source==="propagated") && !box.is_reviewed) {
    add("Duyệt nháp F"+frame,()=>studio._runTrackOp({op:"accept_segment",track_id:id,
      start_frame:frame,end_frame:frame}),"review-one");
  }
  if (track.end_frame != null) {
    add("Mở lại track",()=>studio._runTrackOp({op:"clear_absence",track_id:id,
      start_frame:track.end_frame+1}),"reopen-track");
  } else if (box && frame < studio.sceneData.scene.frame_count-1) {
    add("Kết thúc tại F"+frame,()=>studio._endTrackHere(),"end-track");
  }
}

export function renderCoverage(studio, c) {
  const pane = byId("coverage");
  pane.dataset.complete = String(c.ready_for_qa);
  const lines = [
    el("strong",{},c.ready_for_qa ? "Đủ điều kiện gửi kiểm tra" : "Bản nháp · Còn việc cần kiểm tra"),
    el("span",{},c.saved_count+" nhãn · "+c.missing_count+" vị trí trống · "+c.draft_count+
        " nháp chưa duyệt · "+c.pending_warnings+" cảnh báo · "+c.open_blockers+" lỗi chặn"),
  ];
  if (c.missing_count) lines.push(el("span",{},"Nếu vật thể đã rời cảnh, đặt Kết thúc tại khung cuối còn thấy nó."));
  for (const [track, missing] of Object.entries(c.missing)) {
    lines.push(el("button",{type:"button",dataset:{gap:track},onclick:()=>{
      byId("dialog-export").close();
      jumpTo(studio,track,missing[0]);
    }},track+" · Xem F"+missing[0]+" · thiếu "+missing.length+" khung"));
  }
  lines.push(el("span",{},"Preview không được xuất. Chỉ dùng bản nháp để đối chiếu trước khi nghiệm thu."));
  pane.replaceChildren(...lines);
}
