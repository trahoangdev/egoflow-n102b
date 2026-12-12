import { Vector3 } from "../vendor/three/three.module.js";

export const CAMERA_CHANNELS = [
  "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
  "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
];

/**
 * One depth winner per physical camera pixel. Between cameras, prefer the
 * most head-on ray. The fixed channel and point order break exact ties.
 */
export class LidarColors {
  constructor(positions) {
    this.positions = positions;
    this.colors = new Uint8Array(positions.length).fill(255);
    this.scores = new Float32Array(positions.length / 3).fill(-1);
    this.coverage = 0;
    this.depth = new Float64Array();
    this.winner = new Int32Array();
  }

  addCamera(model, { width, height, data }) {
    const pixelCount = width * height;
    if (this.depth.length < pixelCount) {
      this.depth = new Float64Array(pixelCount);
      this.winner = new Int32Array(pixelCount);
    }
    this.depth.fill(Infinity, 0, pixelCount);
    const point = new Vector3();
    const positions = this.positions;
    for (let i = 0; i < positions.length; i += 3) {
      model.transformPoint(positions[i], positions[i + 1], positions[i + 2], point);
      if (!Number.isFinite(point.z) || point.z < 1) continue;
      const [u, v] = model.pixel(point);
      if (!(u >= 0 && u < width && v >= 0 && v < height)) continue;
      const pixel = Math.floor(v) * width + Math.floor(u);
      if (point.z >= this.depth[pixel]) continue;
      this.depth[pixel] = point.z;
      this.winner[pixel] = i;
    }

    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      if (this.depth[pixel] === Infinity) continue;
      const i = this.winner[pixel];
      model.transformPoint(positions[i], positions[i + 1], positions[i + 2], point);
      const score = Math.fround(point.z / Math.hypot(point.x, point.y, point.z));
      const index = i / 3;
      if (score <= this.scores[index]) continue;
      if (this.scores[index] < 0) this.coverage += 1;
      this.scores[index] = score;
      const channel = pixel * 4;
      this.colors[i] = data[channel];
      this.colors[i + 1] = data[channel + 1];
      this.colors[i + 2] = data[channel + 2];
    }
  }
}
