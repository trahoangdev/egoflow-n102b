// Optional local measurement. Never log key values, sensor bytes or free-form notes.
// A trial is an observation, not a parity check or a claim of time saved.
import { dataset, sourceNamespace } from "./local-session.js";
import { showToast } from "./state.js";
const el=id=>document.getElementById("trial-"+id);
const elapsed=(a,b)=>Math.max(0,Math.round(b-a));
const seconds=ms=>(ms/1000).toFixed(1).replace(".",",")+" s";
const paint=()=>new Promise(resolve=>requestAnimationFrame(resolve));

export class Trial {
  constructor(studio) {
    this.studio=studio;
    this.dialog=el("dialog");
    el("open").onclick=()=>this.open();
    el("form").onsubmit=e=>{e.preventDefault();this.start();};
    el("stop").onclick=()=>this.stop("finished");
    el("file").onclick=()=>this.download();
    el("finish").onclick=()=>{this.stop("finished");this.download();};
    const panel=document.getElementById("camera-strip");
    panel.addEventListener("pointerenter",()=>{this.hover=true;this.camera();});
    panel.addEventListener("pointerleave",()=>{this.hover=false;this.camera();});
    this.dialog.addEventListener("close",()=>this.camera());
    document.addEventListener("visibilitychange",()=>{
      this.camera();
      this.event(document.hidden?"tab_hidden":"tab_visible");
    });
    addEventListener("pagehide",()=>this.stop("interrupted"));
    for (const name of ["pointerdown","keydown","wheel","change"]) {
      document.addEventListener(name,e=>{
        if (!this.running || !e.isTrusted || e.target.closest?.("#trial-dialog,#trial-open,#trial-finish")) return;
        if (!e.target.closest?.("#view-studio,#top-bar,#dialog-export,dialog") && e.target!==document.body) return;
        if (name==="pointerdown" && !e.isPrimary) return;
        if (name==="keydown" && (e.repeat || e.target.matches?.("input,select,textarea,[contenteditable]") ||
          ["Meta","Alt","Shift","Control","Tab"].includes(e.key))) return;
        if (name==="change" && !e.target.matches?.("input:not([type=checkbox]):not([type=radio]),textarea,select")) return;
        const t=performance.now();
        if (name==="wheel") {
          const group=t-(this.lastWheel??-Infinity)<300;
          this.lastWheel=t;
          if (group) return;
        }
        this.event("manual",{input:name,region:e.target.closest?.("#camera-strip")?"camera":
          e.target.closest?.("#panel-qa")?"qc":e.target.closest?.("#three-mount")?"3d":"controls"});
      },{capture:true,passive:true});
    }
  }
  bind(scene) {
    const key=sourceNamespace()+":trial:"+scene;
    if (key===this.key) return;
    this.stop("scene_changed");
    this.key=key;
    this.downloaded=false;
    try { this.data=JSON.parse(sessionStorage.getItem(key)||"null"); }
    catch { this.data=null; }
    this.render();
  }
  open() {
    this.studio.stopPlay();
    const s=this.studio;
    this.clean=!!dataset?.cases[s.sceneToken] && !dataset.cases[s.sceneToken].anchors.length &&
      !s.sceneData?.tracks?.length && !s.draftDirty;
    el("context").textContent=this.running ? "Đang đo phiên này. Đóng cửa sổ để tiếp tục gán nhãn." :
      this.clean ? "Cảnh LiDAR trống. Dùng cùng mã bài và người thử cho lượt CVAT tương ứng." :
      "Tập thử trên cảnh mô phỏng, cảnh có sẵn nhãn hoặc đã chỉnh sửa. Không tính vào đối chứng CVAT.";
    if (!this.clean && !this.running) el("order").value="practice";
    this.dialog.showModal();
    this.camera();
    this.render();
  }
  start() {
    const s=this.studio;
    if (this.running || !s.frameData || s.savingBox || s.draftDirty) {
      showToast("Đợi tải xong và lưu thay đổi trước khi đo.","error");return;
    }
    if (this.data && !this.downloaded && !confirm("Lượt trước chưa tải xuống. Bắt đầu lượt mới và thay thế nhật ký đó?")) return;
    const order=this.clean ? el("order").value : "practice";
    this.data={schema:"egoflow-trial/1", tool:"EgoFlow", scene:s.sceneToken,
      source:dataset ? dataset.kind : "simulation", scene_fingerprint:dataset?.fingerprint || null,
      start_revision:s.sceneData.scene.revision, start_frame:s.frameIndex, start_tracks:s.sceneData.tracks.length,
      task:el("task").value, participant:el("person").value, scenario:el("case").value, order,
      practice:order==="practice", started_at:new Date().toISOString(), events:[]};
    this.running=true;
    this.downloaded=false;
    this.t0=performance.now();
    this.lastWheel=-Infinity;
    this.cameraStart=null;
    this.cameraMs=0;
    this.lastFrame=s.frameIndex;
    this.notices=new Map();
    this.proposals=new Set();
    this.snapshotWarnings();
    this.dialog.close();
    this.camera();
    this.timer=setInterval(()=>this.render(),500);
    this.render();
  }
  snapshotWarnings() {
    if (!this.running) return;
    if (!this.data.practice) {
      for (const [track,rows] of Object.entries(this.studio.sceneData.point_support||{})) {
        for (const row of rows) {
          const key=JSON.stringify([track,row.frame]);
          if (!row.proposal || this.proposals.has(key)) continue;
          this.proposals.add(key);
          this.event("first_proposal",{track, frame:row.frame, geometry:row.proposal,
            source:row.source, warning_id:row.warning_id || null, points:row.points, reasons:row.reasons});
        }
      }
    }
    for(const w of this.studio.sceneData.point_warnings||[]) {
      if (this.notices.has(w.warning_id)) continue;
      this.notices.set(w.warning_id,performance.now());
      this.event("qc_available",{warning_id:w.warning_id,frame:w.frame,track:w.track_id,
                                reasons:w.reasons,points:w.points});
    }
  }
  response(row,state) {
    if(!this.running) return;
    const since=this.notices.get(row.warning_id);
    this.event("qc_decision",{warning_id:row.warning_id,frame:row.frame,track:row.track_id,
      state, since_available_ms:since==null ? null : elapsed(since,performance.now())});
    if(state==="unread") this.notices.set(row.warning_id,performance.now());
  }
  camera() {
    if (!this.running) return;
    const active=!document.hidden && !document.querySelector("dialog[open]") &&
      this.studio.frameData && (this.hover || this.studio.largeCamera);
    const now=performance.now();
    if (active && this.cameraStart==null) this.cameraStart=now;
    if (!active && this.cameraStart!=null) {
      this.cameraMs+=now-this.cameraStart;
      this.cameraStart=null;
    }
  }
  event(type,attributes={}) {
    if(!this.running) return;
    this.data.events.push({type,at_ms:elapsed(this.t0,performance.now()),frame:this.studio.frameIndex,
      track:this.studio.selectedTrackId,...attributes});
  }
  // Wait for the current images and two paint opportunities. Superseded
  // requests are reported separately, never added to completed frame counts.
  async ready(request,startedAt) {
    const s=this.studio;
    const token=this.data;
    const tiles=[...document.querySelectorAll("#rgb-grid > div")];
    await Promise.allSettled(tiles.map(t=>t.cameraImage?.decode()));
    await paint();
    await paint();
    if (!this.running || token!==this.data || request!==s.frameAbort || !s.frameData) return;
    this.event("frame_ready",{wait_ms:elapsed(startedAt,performance.now()),
      changed:s.frameIndex!==this.lastFrame, channels:tiles.filter(t=>t.cameraImage?.naturalWidth&&t.cameraModel).length,
      displayed:tiles.length,lidar:s.frameData.sensor_available});
    this.lastFrame=s.frameIndex;
    this.camera();
  }
  summary() {
    const events=this.data.events;
    const count=type=>events.filter(e=>e.type===type).length;
    const now=performance.now();
    const camera=this.cameraMs+(this.cameraStart!=null ? now-this.cameraStart : 0);
    const frames=events.filter(e=>e.type==="frame_ready");
    return {total_ms:elapsed(this.t0,now), camera_estimate_ms:Math.round(camera),
      manual_actions:count("manual"),frame_changes:frames.filter(e=>e.changed).length,
      frame_wait_ms:frames.reduce((sum,e)=>sum+e.wait_ms,0), frame_loads:frames.length,
      camera_failures:frames.filter(e=>e.channels<e.displayed).length,
      keyframe_saves:count("keyframe"), geometry_edits:events.filter(e=>e.type==="keyframe"&&e.edited).length,
      keyframes_at_end:this.studio.sceneData?.tracks.reduce((sum,t)=>sum+t.keyframe_frames.length,0)??0,
      qc_decisions:count("qc_decision"), background_switches:count("tab_hidden")};
  }
  stop(reason) {
    if (!this.running) return;
    clearInterval(this.timer);
    this.data.summary=this.summary();
    this.data.end_revision=this.studio.sceneData?.scene.revision;
    this.data.ended_at=new Date().toISOString();
    this.data.end_reason=reason;
    this.running=false;
    try { sessionStorage.setItem(this.key,JSON.stringify(this.data)); }
    catch { showToast("Bộ nhớ đầy. Tải nhật ký ngay trước khi rời trang.","error"); }
    this.render();
  }
  render() {
    const m=this.running?this.summary():this.data?.summary;
    el("stats").textContent=m ? (this.running?"Đang đo":"Lượt gần nhất") + " · "+seconds(m.total_ms)+
      " · "+m.manual_actions+" thao tác · "+m.frame_changes+" lần đổi khung\n"+
      "Chờ hiển thị "+seconds(m.frame_wait_ms)+" · Camera ≈ "+seconds(m.camera_estimate_ms)+
      " · "+m.keyframe_saves+" lần lưu mốc · "+m.qc_decisions+" quyết định QC" : "";
    el("open").textContent=this.running ? "● "+seconds(m.total_ms) : "Đo phiên";
    el("open").dataset.active=String(!!this.running);
    el("file").hidden=this.running||!m;
    el("start").hidden=!!this.running;
    el("finish").hidden=el("stop").hidden=!this.running;
    el("form").hidden=!!this.running;
    el("order").disabled=!this.clean;
  }
  download() {
    if(!this.data?.summary || this.running) return;
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([JSON.stringify(this.data,null,2)],{type:"application/json"}));
    link.download="egoflow-"+this.data.task+"-"+this.data.participant+"-"+Date.now()+".json";
    link.click();
    this.downloaded=true;
    setTimeout(()=>URL.revokeObjectURL(link.href),2000);
  }
}
