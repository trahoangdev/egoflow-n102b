"""Prepare local, label-free CVAT 3D tasks. Requires numpy.

python prepare_cvat.py BENCHMARK.zip OUT_DIR [--team TEAM.zip]
CVAT default 3D option 2; https://docs.cvat.ai/docs/workspace/tasks-page/
Never upload the output to a public host. One archive per full scene.
"""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

from hosting.local_scene import LocalDataset
from n1_02b.contract import quat_rotate_vec

CHANNELS = ("CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT","CAM_BACK_LEFT","CAM_BACK","CAM_BACK_RIGHT")
LABELS = ("vehicle.car","vehicle.truck","human.pedestrian","vehicle.bus.rigid")


def transform(q,t):
    a=np.eye(4,dtype=np.float64)
    a[:3,:3]=np.array([quat_rotate_vec(q,axis) for axis in np.eye(3)]).T
    a[:3,3]=t
    return a


def sidecar(frame,channel):
    pose, calibration = (frame.cameras[channel][n] for n in ("ego_pose","calibrated_sensor"))
    lidar_to_world = transform(frame.lidar_ego_pose.rotation_wxyz,frame.lidar_ego_pose.translation_xyz) @ transform(
        frame.lidar_calib.rotation_wxyz,frame.lidar_calib.translation_xyz)
    camera_to_world = transform(pose["rotation"],pose["translation"]) @ transform(
        calibration["rotation"],calibration["translation"])
    # Extrinsics take native point-cloud XYZ into *that image's* optical frame.
    extrinsic = np.linalg.solve(camera_to_world,lidar_to_world)[:3,:]
    intrinsic = np.array(calibration["camera_intrinsic"])
    assert abs(np.linalg.det(extrinsic[:,:3])-1.) < 1e-7
    assert intrinsic.shape == (3,3) and np.linalg.det(intrinsic)>0
    return {"format":"cvat-image-meta", "version":1, "camera":{"intrinsic_matrix":intrinsic.tolist()},
            "extrinsic_matrix":extrinsic.tolist()}


def point_cloud(blob):
    # nuScenes: XYZI ring, CVAT: binary PCD XYZI. The ring field is omitted.
    points=np.frombuffer(blob,dtype="<f4").reshape((-1,5))[:,:4]
    n=len(points)
    if not n or not np.isfinite(points).all():
        raise ValueError("Invalid scan")
    header=("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            "FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    return header.encode("ascii")+points.tobytes()


def convert(ds, token, out):
    name=token.removeprefix("clean-")
    filename=out/(name+".zip")
    count=ds.cases[token]["frames"]
    with ZipFile(filename,"x",compression=ZIP_DEFLATED,compresslevel=3) as archive, (
            out/(name+"-frames.csv")).open("x",newline="",encoding="utf-8") as fp:
        writer=csv.writer(fp)
        writer.writerow(["cvat_frame","egoflow_frame","sample_token","lidar_timestamp_us",*CHANNELS])
        for i in range(count):
            fr=ds.studio.store.get_frame(token,i)
            if set(fr.cameras)!=set(CHANNELS):
                raise ValueError(f"{name} F{i} missing calibration")
            base=f"data/{i:06d}/"
            archive.writestr(base+f"{i:06d}.pcd",point_cloud(ds.lidar(token,i)))
            for number,ch in enumerate(CHANNELS,1):
                fname=base+f"{number:02}_{ch}.jpg"
                jpeg=ds.image(token,i,ch)
                if not jpeg or not jpeg.startswith(b"\xff\xd8"):
                    raise ValueError(f"{name} F{i} missing {ch}")
                archive.writestr(fname,jpeg)
                archive.writestr(fname+".json",json.dumps(sidecar(fr,ch),allow_nan=False,separators=(",",":")))
            writer.writerow([i,fr.frame_index,fr.sample_token,fr.timestamp_us,
                             *(fr.cameras[ch]["timestamp_us"] for ch in CHANNELS)])
    digest=sha256(filename.read_bytes()).hexdigest()
    print(name,count,"PCD",6*count,"RGB",digest[:12],flush=True)
    return digest+"  "+filename.name+"\n"


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("benchmark")
    p.add_argument("output",type=Path)
    p.add_argument("--team")
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    checks=[]
    for file,kind in [(args.benchmark,"benchmark"),(args.team,"team")]:
        if not file:
            continue
        with TemporaryDirectory() as directory:
            ds=LocalDataset(file,directory)
            try:
                if ds.kind!=kind:
                    raise ValueError("Wrong archive")
                for token in (list(ds.cases) if kind=="benchmark" else ["clean-scene-0103"]):
                    assert not ds.studio.store.list_boxes(token)
                    checks.append(convert(ds,token,out))
            finally:
                ds.close()
    (out/"SHA256SUMS.txt").write_text("".join(checks))
    (out/"labels.json").write_text(json.dumps([{"name":name,"type":"cuboid","attributes":[]}
        for name in LABELS],indent=2)+"\n")


if __name__=="__main__":
    main()
