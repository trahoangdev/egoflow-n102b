"""Regression test on the built-in synthetic turn and QC boundary cases."""
import math
from statistics import mean
from types import SimpleNamespace as NS

from n1_02b.contract import AnchorBox, TargetQuery, quat_from_yaw
from n1_02b.curve import predict_interpolation, HermiteConfig
from n1_02b.frame_support import prioritize_frames
from n1_02b.sample_data import _scene_actors


def truth(i):
    actor = next(a for a in _scene_actors(0, i) if a.track_id == "car-turn-02")
    return AnchorBox("turn", i, str(i), 1_000_000+i*500_000, actor.track_id,
                     actor.center_xyz, actor.size_wlh, quat_from_yaw(actor.yaw_rad))


queries = [TargetQuery("turn", i, str(i), 1_000_000+i*500_000, "car-turn-02") for i in range(1,19)]


def error(scale):
    predictions = predict_interpolation(truth(0), truth(19), queries, config=HermiteConfig(tangent_scale_k=scale))
    assert all(not b.approved and b.method_used == "hermite" for b in predictions)
    return mean(math.dist(b.center_xyz,truth(b.frame_index).center_xyz) for b in predictions)


old, new = error(math.nextafter(1., 0.)), error(1.)
print("Synthetic arc MAE (m)", old, new)
assert new < old and new < 0.15
boxes = [NS(source="anchor", track_id="car", frame_index=i, center_xyz=(x,0,1),
            rotation_wxyz=quat_from_yaw(math.radians(yaw))) for i,x,yaw in [(0,0,179),(2,0,-179),(4,8,-179)]]
frames = [NS(frame_index=i,timestamp_us=i*500_000) for i in range(5)]
rows = [dict(frame=i,status="observed",anchors=[i-1,i+1]) for i in (1,3)]
prioritize_frames({"car":rows},boxes,frames)
assert rows[0]["reasons"] == []
assert rows[1]["reasons"] == ["speed_change"] and rows[1]["priority"]
