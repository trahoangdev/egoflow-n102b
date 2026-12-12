import { trackName } from "./state.js";
import { trackColor } from "./viewer3d.js";
import { Vector3 } from "../vendor/three/three.module.js";
import { cameraModel, pose, projectBox } from "./camera-projection.js";

function overlay(ctx, model, points, box, selected) {
  for (const xyz of points) {
    const p = model.toCamera(xyz);
    if (p.z < 1) continue;
    const [x,y] = model.pixel(p);
    ctx.fillStyle = p.z < 12 ? "#ffcd47bb" : "#35ecffad";
    ctx.fillRect(x,y,3,3);
  }
  if (!box) return;
  const canvas = ctx.canvas;
  const lines = projectBox(model,box,canvas.width,canvas.height);
  if (!lines.length) return;
  const preview = box.source === "preview";
  const color = selected ? "#ffd684" : "#"+trackColor(box.track_id).toString(16).padStart(6,"0");
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 5 : 3;
  ctx.setLineDash(preview ? [12,8] : []);
  ctx.beginPath();
  for (const [a,b] of lines) {
    ctx.moveTo(...a);
    ctx.lineTo(...b);
  }
  ctx.stroke();
  const xs = lines.flat().map(p=>p[0]), ys = lines.flat().map(p=>p[1]);
  const left = Math.min(...xs), top = Math.min(...ys);
  canvas.hits.push({id:box.track_id, source:box.source, left, top, right:Math.max(...xs),
                    bottom:Math.max(...ys), segments:lines});
  const state = {preview:"Xem trước",keyframe:"Mốc",interpolated:"Nội suy",
    propagated:"Ngoại suy",prelabel:"Gợi ý"}[box.source];
  const expanded = canvas.closest("#camera-strip")?.classList.contains("zoom");
  const name = trackName(box);
  const exact = expanded && selected && !box.isNew && !name.includes(box.track_id);
  const text = name + (exact ? " · " + box.track_id : "") + " · " + (state || box.source);
  // Prioritise geometry at thumbnail scale, keep full identity on zoom.
  if (!selected) {ctx.restore();return;}
  ctx.font = (selected ? "bold 25px" : "21px") + " sans-serif";
  const length = Math.min(ctx.measureText(text).width+18, canvas.width);
  const x = Math.min(canvas.width-length,left), y = Math.max(0, top-37);
  ctx.fillStyle = "#071823df";
  ctx.fillRect(x,y,length,34);
  ctx.fillStyle = color;
  ctx.fillText(text,x+8,y+25,length-14);
  ctx.restore();
}

// object-fit:contain may leave letterboxing inside the CSS box. Undo that
// before hit-testing, including after a pan or CSS zoom.
function pick(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width/canvas.width,rect.height/canvas.height);
  const x = (event.clientX-rect.left-rect.width/2)/scale + canvas.width/2;
  const y = (event.clientY-rect.top-rect.height/2)/scale + canvas.height/2;
  const hits = (canvas.hits || []).filter(b => x>=b.left && x<=b.right && y>=b.top && y<=b.bottom);
  const area = b => (b.right-b.left)*(b.bottom-b.top);
  return hits.sort((a,b)=>area(a)-area(b))[0];
}

const channels = ["FRONT_LEFT","FRONT","FRONT_RIGHT","BACK_LEFT","BACK","BACK_RIGHT"];
const labels = ["Trước trái","Trước","Trước phải","Sau trái","Sau","Sau phải"];

function enablePan(canvas) {
  let zoom = 1, x = 0, y = 0;
  const apply = () => {
    const dx = (zoom-1)*canvas.clientWidth/2;
    const dy = (zoom-1)*canvas.clientHeight/2;
    x = Math.max(-dx,Math.min(dx,x));
    y = Math.max(-dy,Math.min(dy,y));
    canvas.style.transform = 'translate('+x+'px,'+y+'px) scale('+zoom+')';
  };
  canvas.zoomBy = factor => {
    zoom = Math.min(6,Math.max(1,zoom*factor));
    apply();
  };
  canvas.onwheel = event => {
    event.preventDefault();
    canvas.zoomBy(Math.exp(-event.deltaY/500));
  };
  canvas.onpointerdown = e => {
    canvas.moved = false;
    canvas.setPointerCapture(e.pointerId);
    canvas.onpointermove = move => {
      if (Math.hypot(move.clientX-e.clientX,move.clientY-e.clientY)>3) canvas.moved = true;
      x += move.movementX;
      y += move.movementY;
      apply();
    };
    canvas.onlostpointercapture = () => { canvas.onpointermove = null; };
  };
}

export function renderCamera(studio, box) {
  const {frame, points_xyz} = studio.frameData;
  const strip = document.getElementById("camera-strip");
  const grid = document.getElementById("rgb-grid");
  const status = document.getElementById("rgb-status");
  const key = `${studio.sceneToken}/${frame.frame_index}/${studio.largeCamera || ""}`;
  strip.classList.toggle("zoom", Boolean(studio.largeCamera));
  document.getElementById("zoom-out").hidden = !studio.largeCamera;
  status.textContent = !frame.camera_channels.length ? "Cảnh này thiếu ảnh camera." :
    studio.largeCamera ? "Cuộn để thu phóng · Kéo ảnh để di chuyển" : "Chọn ảnh để phóng to";

  if (grid.dataset.frameKey !== key || !grid.childElementCount) {
    grid.dataset.frameKey = key;
    grid.replaceChildren();
    for (const [index, channel] of channels.entries()) {
      const ch = "CAM_"+channel;
      if (studio.largeCamera && ch !== studio.largeCamera) continue;
      const tile = document.createElement("div");
      const caption = document.createElement("span");
      const canvas = document.createElement("canvas");
      canvas.setAttribute("aria-label", labels[index]);
      tile.dataset.camera = ch;
      tile.append(canvas, caption);
      grid.append(tile);
      caption.textContent = labels[index];
      if (!frame.camera_channels.includes(ch) || (frame.local && !frame.images?.[ch])) {
        caption.textContent += " · Thiếu ảnh";
        continue;
      }
      tile.cameraModel = cameraModel(frame, ch);
      const timestamp = frame.camera_models?.[ch]?.timestamp_us;
      if (!tile.cameraModel) caption.textContent += " · Thiếu hiệu chuẩn";
      if (frame.simulated) caption.textContent += " · Mô phỏng";
      else if (timestamp) caption.textContent += " · Δ " + Math.round((timestamp-frame.timestamp_us)/1000)+" ms";
      const image = new Image();
      tile.cameraImage = image;
      const url = frame.local ? URL.createObjectURL(frame.images[ch]) : null;
      image.onerror = () => {
        if (url) URL.revokeObjectURL(url);
        caption.textContent += " · Lỗi tải ảnh";
      };
      image.onload = () => {
        if (url) URL.revokeObjectURL(url);
        if (!tile.isConnected || studio.frameData?.frame !== frame) return;
        const meta = frame.camera_models?.[ch];
        if (tile.cameraModel && (image.naturalWidth !== meta.width || image.naturalHeight !== meta.height)) {
          tile.cameraModel = null;
          caption.textContent += " · Sai kích thước ảnh";
        }
        canvas.width = image.width;
        canvas.height = image.height;
        renderCamera(studio, studio._selectedFrameBox());
      };
      if (studio.largeCamera) {
        enablePan(canvas);
        canvas.onclick = event => {
          if (canvas.moved) return;
          const hit = pick(canvas, event);
          if (hit && studio._selectTrack(hit.id) && event.detail === 2) studio._focusSelected();
        };
      } else {
        tile.tabIndex = 0;
        tile.setAttribute("role", "button");
        tile.setAttribute("aria-label", `Phóng to camera ${labels[index].toLowerCase()}`);
        tile.onclick = event => {
          const hit = event.detail ? pick(canvas,event) : null;
          if (hit && !studio._selectTrack(hit.id)) return;
          studio.largeCamera = ch;
          studio.trial.event("camera_zoom",{channel:ch});
          studio.trial.camera();
          renderCamera(studio,studio._selectedFrameBox());
        };
        tile.onkeydown = event => {
          if ([" ", "Enter"].includes(event.key)) {
            event.preventDefault();
            event.stopPropagation();
            tile.click();
          }
        };
      }
      image.src = frame.simulated ? frame.camera_models[ch].image_url :
        (url || "/api/scenes/"+encodeURIComponent(studio.sceneToken)+"/frames/"+frame.frame_index+"/camera/"+ch);
    }
  }
  const showPoints = document.getElementById("rgb-points").checked;
  const showBoxes = document.getElementById("rgb-boxes").checked;
  for (const tile of grid.children) {
    const image = tile.cameraImage;
    if (!image?.naturalWidth || !image.complete) continue;
    const canvas = tile.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image,0,0);
    canvas.hits = [];
    canvas.onmousemove = event => {
      const item=pick(canvas,event);
      canvas.title=item ? item.id+" · "+item.source : "";
    };
    const model = tile.cameraModel;
    if (!model) continue;
    if (showPoints) overlay(ctx,model,points_xyz,null);
    if (showBoxes) {
      for (const other of studio._filteredFrameBoxes()) {
        if (other.track_id !== box?.track_id) overlay(ctx,model,[],other,false);
      }
      if (box) overlay(ctx,model,[],box,true);
    }
  }
}

// Axis pairs in the selected object's local coordinate system.
const views = [["pane-top","Trên",0,1],["pane-front","Trước",1,2],["pane-side","Bên",0,2]];
export function renderSections(studio, box) {
  for (const [id] of views) {
    const pane = document.getElementById(id);
    const canvas = pane.querySelector("canvas");
    canvas.hidden = !box;
    if (!box) {
      canvas.track = null;
      canvas.redraw = null;
      canvas.onpointerdown = null;
    }
    pane.querySelector("p").hidden = Boolean(box);
  }
  if (!box) {
    studio.supportCount = null;
    document.getElementById("support").textContent = "";
    return;
  }
  const local = pose(box.center_lidar_xyz,box.rotation_lidar_wxyz).invert();
  const [w,l,h] = box.size_wlh;
  const size = [l,w,h];
  const points = [];
  for (const xyz of studio.frameData.points_xyz) {
    const p = new Vector3(...xyz).applyMatrix4(local).toArray();
    if (p.every((v,i)=>Math.abs(v)<size[i]/2+0.8)) points.push(p);
  }
  const inside = points.filter(p=>p.every((v,i)=>Math.abs(v)<=size[i]/2+1e-5));
  // Persisted boxes use the full-sweep result even when the display is
  // decimated. Unsaved edits and previews are measured on the current cloud.
  const saved = !studio.draftBox && studio.sceneData?.point_support?.[box.track_id]?.find(
    r=>r.frame===studio.frameIndex && r.source===box.source);
  studio.supportCount = saved ? saved.points : studio.frameData.sensor_available ? inside.length : null;
  document.getElementById("support").textContent = studio.supportCount == null ? "Thiếu LiDAR" : studio.supportCount
    ? studio.supportCount+" điểm trong hộp" : "0 điểm · Cần kiểm tra";
  for (const [id,,u,v] of views) {
    const c = document.getElementById(id).querySelector("canvas");
    const front = id === "pane-front";
    const horizontal = front && !studio.rearSection ? -1 : 1;
    const ctx = c.getContext("2d");
    if (!c.observer) {
      c.observer = new ResizeObserver(() => c.redraw?.());
      c.observer.observe(c.parentElement);
      c.zoomBy = factor => {
        c.zoomLevel = Math.max(0.35,Math.min(6,(c.zoomLevel || 1)*factor));
        c.redraw?.();
      };
      c.onwheel = e => {
        e.preventDefault();
        c.zoomBy(Math.exp(-e.deltaY/500));
      };
      c.ondblclick = () => { c.zoomLevel = 1; c.redraw?.(); };
    }
    if (c.track !== box.track_id) c.zoomLevel = 1;
    c.track = box.track_id;
    c.redraw = () => {
      const width = c.clientWidth, height = c.clientHeight;
      if (!width || !height) return;
      const dpr = Math.min(2,devicePixelRatio);
      c.width = Math.round(width*dpr);
      c.height = Math.round(height*dpr);
      ctx.setTransform(dpr,0,0,dpr,width*dpr/2,height*dpr/2);
      const scale = Math.min(width/(size[u]+1),height/(size[v]+0.8))*c.zoomLevel;
      function paint(delta, dims) {
        ctx.clearRect(-width/2,-height/2,width,height);
        for (const p of points) {
          ctx.fillStyle = p.every((n,i)=>Math.abs(n-delta[i])<=dims[i]/2+1e-5) ? "#ffca63" : "#839bb3";
          ctx.fillRect(horizontal*p[u]*scale-1,-p[v]*scale-1,2,2);
        }
        const x = horizontal*delta[u]*scale, y = -delta[v]*scale;
        const w = dims[u]*scale, h = dims[v]*scale;
        ctx.strokeStyle = "#ffd684";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x-w/2,y-h/2,w,h);
        ctx.fillStyle = "#defaff";
        for (const dx of [-1,1]) for (const dy of [-1,1]) ctx.fillRect(x+dx*w/2-4,y+dy*h/2-4,8,8);
      }
      paint([0,0,0],size);
      c.onpointerdown = e => {
        if (!studio._isEditable() || e.button !== 0 || !e.isPrimary) return;
        studio.stopPlay();
        const x = (e.offsetX-width/2)*horizontal, y = height/2-e.offsetY;
        const edgeX = Math.abs(x)-size[u]*scale/2, edgeY = Math.abs(y)-size[v]*scale/2;
        if (edgeX>9 || edgeY>9) return;
        const resize = Math.abs(edgeX)<9 && Math.abs(edgeY)<9;
        const frame = studio.frameIndex;
        c.setPointerCapture(e.pointerId);
        let pending;
        const update = event => {
          const delta = [0,0,0], dims = [...size];
          delta[u] = horizontal*(event.clientX-e.clientX)/scale;
          delta[v] = (e.clientY-event.clientY)/scale;
          if (resize) {
            for (const [axis,sign] of [[u,Math.sign(x)],[v,Math.sign(y)]]) {
              dims[axis] = Math.max(0.1,Math.min(40,size[axis]+sign*delta[axis]));
              delta[axis] = sign*(dims[axis]-size[axis])/2;
            }
          }
          paint(delta,dims);
          return {...box, size_wlh:[dims[1],dims[0],dims[2]],
            center_lidar_xyz:new Vector3(...delta).applyMatrix4(local.clone().invert()).toArray()};
        };
        c.onpointermove = move => {
          cancelAnimationFrame(pending);
          pending = requestAnimationFrame(()=>update(move));
        };
        const stop = () => {
          cancelAnimationFrame(pending);
          c.onpointermove = c.onpointerup = c.onlostpointercapture = null;
          c.redraw?.();
        };
        c.onlostpointercapture = stop;
        c.onpointerup = end => {
          const moved = Math.hypot(end.clientX-e.clientX,end.clientY-e.clientY)>1;
          const edited = update(end);
          stop();
          if (moved && frame === studio.frameIndex && studio._selectedFrameBox() === box) studio._editDraftGeometry(edited);
        };
      };
    };
    c.redraw();
  }
}
