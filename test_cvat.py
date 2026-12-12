"""Verify every sensor payload and project test points independently via nuScenes devkit."""
from argparse import ArgumentParser
from csv import reader
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.utils.geometry_utils import transform_matrix
from hosting.local_scene import LocalDataset
from prepare_cvat import CHANNELS


def pose(t, inverse=False):
    return transform_matrix(t["translation"], Quaternion(t["rotation"]), inverse=inverse)


def verify(scene, ds, directory):
    name=scene.removeprefix("clean-")
    path=directory/(name+".zip")
    assert sha256(path.read_bytes()).hexdigest()+"  "+path.name in (directory/"SHA256SUMS.txt").read_text().splitlines()
    n=ds.cases[scene]["frames"]
    with (directory/(name+"-frames.csv")).open() as f:
        mapping=list(reader(f))[1:]
    assert len(mapping)==n
    worst=0
    with ZipFile(path) as z:
        assert len(z.infolist())==n*13 and len(z.NameToInfo)==n*13
        for i in range(n):
            fr=ds.studio.store.get_frame(scene,i)
            prefix=f"data/{i:06d}/"
            header,body=z.read(prefix+f"{i:06d}.pcd").split(b"DATA binary\n",1)
            cloud=np.frombuffer(body,dtype="<f4").reshape(-1,4)
            raw=np.frombuffer(ds.lidar(scene,i),dtype="<f4").reshape(-1,5)
            assert f"POINTS {len(raw)}\n".encode() in header
            assert np.array_equal(cloud,raw[:,:4]) and np.all(np.isfinite(cloud))
            assert mapping[i]==[str(i),str(i),fr.sample_token,str(fr.timestamp_us),
                *[str(fr.cameras[c]["timestamp_us"]) for c in CHANNELS]]
            world=transform_matrix(fr.lidar_ego_pose.translation_xyz,Quaternion(fr.lidar_ego_pose.rotation_wxyz))
            world=world@transform_matrix(fr.lidar_calib.translation_xyz,Quaternion(fr.lidar_calib.rotation_wxyz))
            for j,ch in enumerate(CHANNELS,1):
                image=prefix+f"{j:02}_{ch}.jpg"
                raw=z.read(image)
                assert raw==ds.image(scene,i,ch)
                cam=fr.cameras[ch]
                with Image.open(BytesIO(raw)) as im:
                    assert im.size==(cam["width"],cam["height"])
                    im.load()
                meta=json.loads(z.read(image+".json"))
                assert set(meta)=={"format","version","camera","extrinsic_matrix"}
                assert meta["format"]=="cvat-image-meta" and meta["version"]==1
                e=np.array(meta["extrinsic_matrix"])
                k=np.array(meta["camera"]["intrinsic_matrix"])
                assert e.shape==(3,4) and k.shape==(3,3)
                assert np.isfinite(e).all() and np.linalg.det(k)>0
                expected=pose(cam["calibrated_sensor"],True)@pose(cam["ego_pose"],True)@world
                np.testing.assert_allclose(e,expected[:3,:4],atol=1e-8,rtol=0)
                np.testing.assert_allclose(k,cam["calibrated_sensor"]["camera_intrinsic"],atol=1e-10,rtol=0)
                xyz=np.vstack((cloud[::21,:3].T,np.ones(len(cloud[::21]))))
                a=k@e@xyz
                b=k@expected[:3]@xyz
                ok=b[2]>2
                assert ok.any()
                ap=a[:2,ok]/a[2,ok]
                bp=b[:2,ok]/b[2,ok]
                worst=max(worst,float(np.max(np.abs(ap-bp))))
    assert worst<.1
    print(f"{name} | {n} full PCD | {6*n} JPEG | {6*n} sidecars | max Δ {worst:.2g} px",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("benchmark")
    p.add_argument("output",type=Path)
    p.add_argument("--team")
    args=p.parse_args()
    for source,kind in [(args.benchmark,"benchmark"),(args.team,"team")]:
        if source:
            with TemporaryDirectory() as root:
                ds=LocalDataset(source,root)
                try:
                    assert ds.kind==kind
                    for scene in ds.cases if kind=="benchmark" else ["clean-scene-0103"]:
                        verify(scene,ds,args.output)
                finally:
                    ds.close()
