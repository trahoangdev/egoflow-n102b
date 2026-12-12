"""Independent calibration and pixel check. Supply the original TEAM archive on disk.

Requires nuscenes-devkit, Pillow and Node 22+. Fixtures are static global boxes
placed in front of each real lens. They are not reference detections.
"""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.eval.common.utils import boxes_to_sensor
from nuscenes.utils.geometry_utils import view_points
from hosting.local_scene import LocalDataset
from n1_02b.contract import box_global_to_lidar, box_lidar_to_global

PIXEL_TOLERANCE = 0.1
CHANNELS = {"CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK",
            "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}


def test_archive(data):
    def table(name):
        return {r["token"]:r for r in json.loads(data.archive.read(data.prefix+"v1.0-mini/"+name+".json"))}

    scenes, samples, sd, sensors, calibration, ego = map(table,
        ["scene","sample","sample_data","sensor","calibrated_sensor","ego_pose"])
    index = {}
    for row in sd.values():
        if row["is_key_frame"]:
            ch = sensors[calibration[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
            index[row["sample_token"],ch] = row

    def match(actual, reference):
        for key in ("translation", "rotation"):
            np.testing.assert_allclose(actual[key], reference[key], rtol=0, atol=1e-12)

    def refs(token, channel):
        raw = index[token,channel]
        return raw, ego[raw["ego_pose_token"]], calibration[raw["calibrated_sensor_token"]]

    cases, expected, offsets, seen = [], [], [], set()
    for scene in [s for s in data.cases if s.startswith("clean-")]:
        original = next(r for r in scenes.values() if "clean-"+r["name"] == scene)
        sample = original["first_sample_token"]
        static = {}
        for i in range(data.cases[scene]["frames"]):
            frame = data.dispatch(["GET",f"/api/scenes/{scene}/frames/{i}?include_points=0",{}])["frame"]
            source = data.studio.store.get_frame(scene,i)
            assert sample == frame["sample_token"] and sample not in seen
            seen.add(sample)
            assert set(frame["camera_channels"]) == CHANNELS
            ref, lp, lc = refs(sample,"LIDAR_TOP")
            assert frame["lidar_filename"] == ref["filename"] and frame["timestamp_us"] == ref["timestamp"]
            assert data.lidar(scene,i) == data.archive.read(data.prefix+ref["filename"])
            match(frame["lidar_transforms"][0],lc)
            match(frame["lidar_transforms"][1],lp)
            for ch in sorted(CHANNELS):
                m = frame["camera_models"][ch]
                ref, pose, calib = refs(sample,ch)
                assert m["sample_data_token"] == ref["token"] and m["timestamp_us"] == ref["timestamp"]
                assert source.cameras[ch]["filename"] == ref["filename"]
                img = Image.open(BytesIO(data.image(scene,i,ch)))
                assert img.size == (m["width"],m["height"]) == (ref["width"],ref["height"])
                img.verify()
                match(m["calibration"],calib)
                match(m["pose"],pose)
                np.testing.assert_allclose(m["calibration"]["camera_intrinsic"],calib["camera_intrinsic"],rtol=0,atol=1e-12)
                offsets.append(m["timestamp_us"] - frame["timestamp_us"])
                # Compare the same object on adjacent sweeps. Reposition if the
                # scene changes too much to keep all 8 corners in the image.
                for fresh in (False,True):
                    if i%2==0 or fresh:
                        p = Quaternion(calib["rotation"]).rotate([0,0,24]) + np.array(calib["translation"])
                        g = Quaternion(pose["rotation"]).rotate(p) + np.array(pose["translation"])
                        static[ch] = SimpleNamespace(translation=g,size=[1.85,4.48,1.69],
                            rotation=Quaternion(axis=[0,0,1], angle=0.29*i).elements)
                    fixture = static[ch]
                    box = boxes_to_sensor([fixture],pose,calib)[0]
                    corners = view_points(box.corners(),np.array(calib["camera_intrinsic"]),normalize=True).T[:,:2]
                    if (corners > 1).all() and (corners < np.array(img.size)-2).all():
                        break
                else:
                    raise AssertionError((scene,i,ch,"reference clipped"))
                center, q = box_global_to_lidar(fixture.translation,fixture.rotation,source.lidar_calib,source.lidar_ego_pose)
                lidar = boxes_to_sensor([fixture],lp,lc)[0]
                np.testing.assert_allclose(center,lidar.center,atol=1e-8,rtol=0)
                g,qg = box_lidar_to_global(center,q,source.lidar_calib,source.lidar_ego_pose)
                np.testing.assert_allclose(g,fixture.translation,atol=1e-8,rtol=0)
                assert abs(abs(np.dot(qg,fixture.rotation))-1) < 1e-9
                expected.append(corners)
                cases.append(dict(frame=dict(timestamp_us=frame["timestamp_us"],lidar_transforms=frame["lidar_transforms"],
                    camera_models={ch:m}),ch=ch,box=dict(center_lidar_xyz=center,rotation_lidar_wxyz=q,size_wlh=fixture.size)))
            sample = samples[sample]["next"]
        assert not sample

    run = subprocess.run(["node","--experimental-default-type=module","test_camera.mjs","--devkit"],
        input=json.dumps(cases),text=True,stdout=subprocess.PIPE,check=True,cwd=Path(__file__).parent)
    pixels = json.loads(run.stdout)
    assert len(pixels) == len(cases) == 486 and len(seen)==81 and min(offsets)<0<max(offsets)
    worst = 0
    for actual, reference in zip(pixels, expected):
        assert len(actual) == 24
        distances = np.linalg.norm(np.array(actual)[:,None,:]-reference[None,:,:],axis=2)
        assert np.all(np.bincount(np.argmin(distances,axis=1),minlength=8)==3)
        worst = max(worst,float(distances.min(axis=1).max()))
    assert worst < PIXEL_TOLERANCE, worst
    print(f"CAM-01/02 PASS · {len(seen)} LiDAR · {len(cases)} cameras · {8*len(cases)} corners")
    print(f"Δ camera−LiDAR [{min(offsets)/1000}, {max(offsets)/1000}] ms · max error {worst:.4g} px (limit {PIXEL_TOLERANCE})")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        dataset=LocalDataset(sys.argv[1],temp)
        try:
            test_archive(dataset)
        finally:
            dataset.close()
