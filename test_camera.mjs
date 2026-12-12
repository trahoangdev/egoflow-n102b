// Run with node --experimental-default-type=module test_camera.mjs
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {cameraModel, projectBox, clipSegment} from "./n1_02b/web/js/camera-projection.js";
const unit={translation:[0,0,0],rotation:[1,0,0,0]};
const intrinsic=[[400,0,400],[0,400,225],[0,0,1]];
const cam={sample_data_token:"t", timestamp_us:12000, width:800, height:450,
  calibration:{...unit,camera_intrinsic:intrinsic}, pose:{...unit,translation:[2,0,0]}};
const frame={timestamp_us:0, lidar_transforms:[unit,unit],camera_models:{T:cam}};
const model=cameraModel(frame,"T");
const project=(center,size=[2,4,2])=>projectBox(model,{
  center_lidar_xyz:center,rotation_lidar_wxyz:unit.rotation,size_wlh:size},800,450);
assert.deepEqual(model.pixel(model.toCamera([2,0,10])),[400,225]);
assert.deepEqual(model.pixel(model.toCamera([3,1,10])),[440,265]);
assert.deepEqual(model.pixel(model.toCamera([2,0,5])),[400,225]);
const deg90={...unit,rotation:[Math.SQRT1_2,0,0,Math.SQRT1_2]};
const shifted=cameraModel({...frame,lidar_transforms:[unit,deg90]},"T");
assert.ok(Math.abs(shifted.pixel(shifted.toCamera([0,-3,10]))[0]-440)<1e-10);
assert.equal(project([2,0,10]).length,12);
assert.equal(project([2,0,-3]).length,0);
assert.equal(project([40,0,8]).length,0);
for (const lines of [project([2,0,0.15],[0.08,0.08,0.2]),project([10,0,8])]) {
  assert.ok(lines.length);
  assert.ok(lines.flat().every(([x,y])=>x>=-1e-6&&x<=799.000001&&y>=-1e-6&&y<=449.000001));
}
assert.deepEqual(clipSegment([-3,250],[802,250],800,450),[[0,250],[799,250]]);
for (const patch of [{width:0},{calibration:null},{pose:null},{timestamp_us:NaN},
  {sample_data_token:""},{pose:{translation:[0,0,0],rotation:[0,0,0,0]}},
  {calibration:{...unit,camera_intrinsic:[[1,0,0],[0,0,1],[0,0,1]]}}]) {
  assert.equal(cameraModel({...frame,camera_models:{T:{...cam,...patch}}},"T"),null);
}
assert.equal(cameraModel(frame,"MISSING"),null);
assert.equal(cameraModel({...frame,lidar_transforms:[unit]},"T"),null);
if (process.argv.includes("--devkit")) {
  const cases=JSON.parse(readFileSync(0,"utf8"));
  const output=cases.map(({frame,ch,box})=>{
    const {width,height}=frame.camera_models[ch];
    return projectBox(cameraModel(frame,ch),box,width,height).flat();
  });
  process.stdout.write(JSON.stringify(output));
} else console.log("Pass · calibration, motion, pinhole, near plane, clipping, missing data");
