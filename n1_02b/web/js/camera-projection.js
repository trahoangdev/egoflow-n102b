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
  if (!valid(model?.pose) || !valid(model.calibration) || !k?.[1] ||
      ![k[0]?.[0],k[0]?.[2],k[1][1],k[1][2]].every(Number.isFinite) ||
      !(k[0][0]>0 && k[1][1]>0) || frame.lidar_transforms?.length !== 2 || !frame.lidar_transforms.every(valid)) return null;
  const [lidar, ego] = frame.lidar_transforms;
  const matrix = transform(model.pose).multiply(transform(model.calibration)).invert()
    .multiply(transform(ego)).multiply(transform(lidar));
  return {
    toCamera: p => new Vector3(...p).applyMatrix4(matrix),
    transformPoint: (x, y, z, out) => out.set(x, y, z).applyMatrix4(matrix),
    pixel: p => [k[0][0]*p.x/p.z + k[0][2], k[1][1]*p.y/p.z + k[1][2]],
  };
}
