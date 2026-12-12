"""A pinhole rig for the procedural sample only. Never synthesize missing nuScenes data."""
import math
from .contract import quat_mul, quat_from_yaw
from .sample_data import _ego_pose_fn, _DT_US, _BASE_TIMESTAMP_US

SHAPE = 896, 504
LENGTHS = 20, 16, 12
ANGLES = dict(FRONT_LEFT=60, FRONT=0, FRONT_RIGHT=-60, BACK_LEFT=120, BACK=180, BACK_RIGHT=-120)


def rig(scene, frame):
    width, height = SHAPE
    focal = (width/2)/math.tan(math.radians(75/2))
    timestamp = _BASE_TIMESTAMP_US + scene*100_000_000 + frame*_DT_US
    ego = _ego_pose_fn(scene, frame)
    models = {}
    # x right, y down, z forward in camera coordinates. Pitch down at the road.
    tilt = math.radians(6) / 2
    orientation = quat_mul((math.cos(tilt),0,math.sin(tilt),0), (0.5,-0.5,0.5,-0.5))
    for channel, degrees in ANGLES.items():
        a = math.radians(degrees)
        name = f"{scene+1}-{frame:02}-{channel}"
        models["CAM_"+channel] = dict(
            width=width, height=height, timestamp_us=timestamp, sample_data_token="sim-"+name,
            image_url="/simulation/"+name+".webp",
            pose=dict(translation=ego.translation_xyz, rotation=ego.rotation_wxyz),
            calibration=dict(
                translation=[0.4+0.65*math.cos(a), 0.65*math.sin(a), 1.68],
                rotation=quat_mul(quat_from_yaw(a),orientation),
                camera_intrinsic=[[focal,0,width/2],[0,focal,height/2],[0,0,1]],
            ),
        )
    return models


def attach_rig(frame):
    if frame.get("camera_channels"):
        return
    idx = frame["frame_index"]
    for scene, length in enumerate(LENGTHS):
        if 0 <= idx < length and frame["sample_token"] == f"sample-scene-{scene+1:04}-f{idx:03}":
            models = rig(scene, idx)
            if models["CAM_FRONT"]["timestamp_us"] == frame["timestamp_us"]:
                frame.update(simulated=True, camera_models=models, camera_channels=sorted(models))
            return
