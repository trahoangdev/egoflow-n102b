import { Matrix4, Vector3, Quaternion } from "../vendor/three/three.module.js";

export function pose(translation, [w, x, y, z]) {
  return new Matrix4().makeRotationFromQuaternion(new Quaternion(x, y, z, w).normalize())
    .setPosition(...translation);
}

function transform(t) {
  return pose(t.translation, t.rotation);
}

export function cameraModel(frame, channel) {
  const model = frame.camera_models?.[channel];
  const k = model?.calibration?.camera_intrinsic;
  const valid = t => t?.rotation?.length === 4 && t.translation?.length === 3 &&
    t.rotation.every(Number.isFinite) && t.translation.every(Number.isFinite) && Math.hypot(...t.rotation)>0;
  if (!model?.sample_data_token || !Number.isFinite(model.timestamp_us) || !Number.isFinite(frame.timestamp_us)
      || !(model.width > 0 && model.height > 0)
      || !valid(model.pose) || !valid(model.calibration) || !k?.[1] ||
      !k.slice(0,2).every(row=>Array.isArray(row) && row.length===3 && row.every(Number.isFinite)) ||
      k[2]?.[0] !== 0 || k[2]?.[1] !== 0 || k[2]?.[2] !== 1 ||
      !(k[0][0]>0 && k[1][1]>0) || frame.lidar_transforms?.length !== 2 || !frame.lidar_transforms.every(valid)) return null;
  const [lidar, ego] = frame.lidar_transforms;
  const matrix = transform(model.pose).multiply(transform(model.calibration)).invert()
    .multiply(transform(ego)).multiply(transform(lidar));
  return {
    toCamera: p => new Vector3(...p).applyMatrix4(matrix),
    transformPoint: (x, y, z, out) => out.set(x, y, z).applyMatrix4(matrix),
    pixel: p => [(k[0][0]*p.x + k[0][1]*p.y)/p.z + k[0][2],
                 (k[1][0]*p.x + k[1][1]*p.y)/p.z + k[1][2]],
  };
}

// Clip in camera space before dividing by depth, then to the image rectangle.
export function clipSegment(a,b,width,height) {
  const [x,y] = a, dx = b[0]-x, dy = b[1]-y;
  let lo=0, hi=1;
  for (const [p,q] of [[-dx,x],[dx,width-1-x],[-dy,y],[dy,height-1-y]]) {
    if (p === 0) {
      if (q < 0) return null;
    } else {
      if (p < 0) lo = Math.max(lo,q/p);
      else hi = Math.min(hi,q/p);
      if (lo > hi) return null;
    }
  }
  return [[x+lo*dx,y+lo*dy],[x+hi*dx,y+hi*dy]];
}

export function projectBox(model,box,width,height) {
  if (!model) return [];
  const [w,l,h] = box.size_wlh;
  const matrix = pose(box.center_lidar_xyz,box.rotation_lidar_wxyz);
  const corners = Array.from({length:8}, (_,i) => {
    const p = new Vector3(i&1 ? l/2 : -l/2, i&2 ? w/2 : -w/2, i&4 ? h/2 : -h/2);
    return model.toCamera(p.applyMatrix4(matrix).toArray());
  });
  const lines = [];
  for (let i=0;i<8;i++) {
    for (const bit of [1,2,4]) {
      if (i & bit) continue;
      const a = corners[i].clone(), b = corners[i|bit].clone();
      if (Math.max(a.z,b.z) < 0.1) continue;
      for (const [p,q] of [[a,b],[b,a]]) {
        if (p.z < 0.1) p.lerp(q,(0.1-p.z)/(q.z-p.z));
      }
      const line = clipSegment(model.pixel(a),model.pixel(b),width,height);
      if (line) lines.push(line);
    }
  }
  return lines;
}
