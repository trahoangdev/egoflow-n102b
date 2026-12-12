export const angles = {
  FRONT_LEFT: "Trước trái", FRONT: "Trước", FRONT_RIGHT: "Trước phải",
  BACK_LEFT: "Sau trái", BACK: "Sau", BACK_RIGHT: "Sau phải",
};

export async function readScene(file) {
  if (file.size > 100 * 1024 * 1024) throw Error("size");
  const bytes = await file.arrayBuffer();
  const view = new DataView(bytes);
  const frames = Object.fromEntries(Object.keys(angles).map(key => [key, []]));
  const decoder = new TextDecoder();
  let offset = 0;
  while (view.getUint32(offset, true) === 0x04034b50) {
    const flags = view.getUint16(offset + 6, true);
    const compression = view.getUint16(offset + 8, true);
    const size = view.getUint32(offset + 18, true);
    const length = view.getUint16(offset + 26, true);
    const start = offset + 30 + length + view.getUint16(offset + 28, true);
    if (flags & 9 || start + size > bytes.byteLength) throw Error("zip");
    const name = decoder.decode(new Uint8Array(bytes, offset + 30, length));
    const match = name.match(/\/scene-0916\/samples\/CAM_([A-Z_]+)\/[^/]+__(\d+)\.jpg$/);
    if (match && Object.hasOwn(frames, match[1])) {
      if (compression || view.getUint16(start) !== 0xffd8) throw Error("jpg");
      frames[match[1]].push({time: Number(match[2]), image: file.slice(start, start + size, "image/jpeg")});
    }
    offset = start + size;
  }
  for (const stream of Object.values(frames)) {
    if (stream.length !== 41) throw Error("count");
    stream.sort((left, right) => left.time - right.time);
  }
  for (const stream of Object.values(frames)) {
    if (stream.some((frame, index) => Math.abs(frame.time - frames.FRONT[index].time) > 150000)) throw Error("sync");
  }
  return frames;
}
