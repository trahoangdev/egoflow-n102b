"""Run v0.6 track cases with known answers. Optional repeat on two clean nuScenes scenes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import sys

from hosting.api.studio import DemoRequest, sample_seed
from hosting.local_scene import LocalDataset
from n1_02b.config import load_config
from n1_02b.service import ApiError, StudioService
from n1_02b.store import StudioStore
from n1_02b.quality import count_points_in_lidar_box


def test_point_boundaries():
    from math import cos, sin, pi
    from n1_02b.contract import quat_rotate_vec
    q = (cos(pi/8), 0., sin(pi/8), 0.)
    # Rotated top edge sticks outside a radius based on XY only.
    points = [quat_rotate_vec(q, p) for p in [
        (2., 1., 2.), (-2., -1., -2.), (2.000001, .9, 0.), (2.0001, .9, 0.),
        (1., 1.0001, 0.), (0., 0., 2.0001)]]
    assert count_points_in_lidar_box(points, (0.,0.,0.), (2.,4.,4.), q) == 3


def exercise(studio, token, reopen):
    path = "/api/scenes/" + token
    confirmed = "keyframe"
    draft = "interpolated"
    tail = "propagated"
    car = "Car_001"

    def get(suffix=""):
        return DemoRequest().dispatch(studio, ["GET", path + suffix, {}])

    def put(suffix, method="POST", **fields):
        fields["base_revision"] = studio.store.get_scene(token).revision
        return DemoRequest().dispatch(studio, [method, path + suffix, fields])

    def frame(i):
        return get(f"/frames/{i}?include_points=0")

    def label(i, tid=car, delta=0):
        return put("/boxes", track_id=tid, class_name="car", frame_index=i,
                   frame="global", center_xyz=[20 + i + delta, 5.0 * int(tid[-1]), 1],
                   size_wlh=[1.8, 4.2, 1.7], yaw_deg=i*3)

    def op(action, **fields):
        return put("/tracks/op", op=action, track_id=car, **fields)

    def sources(tid=car):
        return {b.frame_index:b.source for b in studio.store.list_track_boxes(token,tid)}

    def remove(i):
        return put(f"/boxes/{i}/{car}", method="DELETE")

    def expect(code, call):
        before = get()["scene"]["revision"]
        try:
            call()
        except ApiError as exc:
            assert exc.code == code, (code, exc)
        else:
            raise AssertionError(f"Missing {code}")
        assert get()["scene"]["revision"] == before

    def report(case):
        print(token, case, "OK")

    if get()["scene"]["status"] == "todo":
        put("/workflow", action="claim")
    label(0)
    revision = get()["scene"]["revision"]
    assert frame(4)["previews"][0]["track_id"] == car and sources() == {0:confirmed}
    assert not frame(4)["boxes"] and get()["scene"]["revision"] == revision
    expect("unbounded_source",lambda:op("propagate",frame_index=0,steps=2))
    report("TR-01")
    label(0,"Car_002")
    assert sources() == sources("Car_002") == {0:confirmed}
    report("TR-02")
    label(0,"Car_003")
    assert {b["track_id"] for b in frame(4)["previews"]} == {car,"Car_002","Car_003"}
    label(4)
    assert sources("Car_002") == sources("Car_003") == {0:confirmed}
    report("TR-11")
    first = {0:confirmed,1:draft,2:draft,3:draft,4:confirmed,5:tail,6:tail,7:tail,8:tail}
    assert sources() == first, sources()
    expect("unbounded_steps",lambda:op("propagate",frame_index=4,steps=5))
    expect("unbounded_source",lambda:op("propagate",frame_index=8,steps=2))
    report("TR-03")
    far = next(p for p in frame(12)["previews"] if p["track_id"]==car)
    assert far["source_anchors"] == [4] and sources() == first
    assert far["center_xyz"] == [24,5,1] and far["box_id"] is None
    report("TR-12")
    label(7)
    second = {**first,5:draft,6:draft,7:confirmed,8:tail,9:tail,10:tail}
    assert sources() == second, sources()
    report("TR-04")
    label(8)
    assert sources() == {k:(confirmed if k==8 else v) for k,v in second.items() if k<10}
    report("TR-05")
    remove(8)
    assert sources() == second, sources()
    remove(7)
    assert sources() == first, sources()
    remove(4)
    assert sources() == {0:confirmed}
    assert sources("Car_002") == {0:confirmed}
    expect("last_anchor",lambda: remove(0))
    report("TR-06")
    label(4)
    studio = reopen()
    assert sources() == first
    assert next(t for t in get()["tracks"] if t["track_id"] == car)["keyframe_frames"] == [0,4]
    assert next(b for b in frame(4)["boxes"] if b["track_id"] == car)["source"] == confirmed
    report("TR-07")
    end = get()["scene"]["frame_count"]-1
    expect("anchor_conflict",lambda:op("mark_absence",start_frame=3,end_frame=end,reason="exited_scene"))
    expect("anchor_conflict",lambda:op("truncate",frame_index=2,direction="after"))
    op("mark_absence",start_frame=7,end_frame=end,reason="exited_scene")
    assert sources() == {k:v for k,v in first.items() if k<=6}
    expect("track_outside",lambda:label(8))
    assert get()["coverage"]["lifetimes"][car]["end_frame"]==6
    report("TR-08")
    label(3,"Car_004")
    assert not any(p["track_id"]=="Car_004" for p in frame(2)["boxes"]+frame(2)["previews"])
    assert not any(p["track_id"]==car for p in frame(7)["boxes"]+frame(7)["previews"])
    report("TR-13")
    notice = next(w for w in get()["point_warnings"] if w["track_id"]==car and w["frame"]==2)
    uid = notice["warning_id"]
    before = sources()
    put("/qc/review",warning_id=uid,state="acknowledged")
    studio = reopen()
    assert next(w for w in get()["point_warnings"] if w["warning_id"]==uid)["state"]=="acknowledged"
    put("/qc/review",warning_id=uid,state="resolved",note="verified")
    assert before == sources() and get()["point_history"][-1]["state"]=="resolved"
    label(2,delta=1.3)
    expect("stale_warning",lambda:put("/qc/review",warning_id=uid,state="resolved"))
    assert not get()["point_history"][-1]["active_version"]
    put("/undo")
    assert before == sources() and get()["point_history"][-1]["active_version"]
    report("TR-09")
    assert frame(12)["previews"]
    for fmt in ("standard","audit","nuscenes"):
        exp = get("/export?format="+fmt)
        out = exp["payload"]
        assert hashlib.sha256(json.dumps(out,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()==exp["sha256"]
        assert not out["release_ready"] and out["coverage"]["missing"]["Car_002"]
        assert out["point_history"][-1]["note"]=="verified"
        if fmt == "standard":
            pairs = [(b["track_id"],b["frame_index"]) for f in out["frames"] for b in f["boxes"]]
            assert len(set(pairs)) == len(pairs) and all(i<=6 for t,i in pairs if t==car)
            assert all(b["source"]!="preview" for f in out["frames"] for b in f["boxes"])
            assert [i for t,i in pairs if t==car]==list(range(7))
    expect("incomplete_scene",lambda:put("/workflow",action="submit_qa"))
    report("TR-10")
    op("clear_absence",start_frame=7,end_frame=end)
    assert sources() == first
    put("",method="PATCH",auto_interpolate=False)
    assert sources()=={0:confirmed,4:confirmed}, sources()
    assert sources("Car_002")=={0:confirmed}
    put("",method="PATCH",auto_interpolate=True,curve_mode="linear")
    assert sources()==first
    assert studio.store.get_box(token,2,car).attributes["provenance"]["method_requested"]=="linear"
    studio = reopen()
    put("/undo")
    assert not get()["scene"]["auto_interpolate"] and sources()=={0:confirmed,4:confirmed}
    put("/undo")
    assert get()["scene"]["auto_interpolate"] and sources()==first
    put("/undo")
    assert sources()==before and get()["coverage"]["lifetimes"][car]["end_frame"]==6
    print("Settings, End Track and undo after reload OK")
    created = put("/boxes", class_name="car", frame_index=0,
                   frame="global", center_xyz=[12, 3, 1], yaw_deg=0)["box"]["track_id"]
    put("/tracks/op",op="delete_track",track_id=created)
    expect("retired_track",lambda:put("/boxes",track_id=created,frame_index=0,center_xyz=[0,1,0],yaw_deg=0))
    assert put("/boxes",frame_index=0,center_xyz=[1,2,0],yaw_deg=0)["box"]["track_id"]!=created
    print("Non-reused IDs OK")
    return studio


def run_suite(archive=None):
    with TemporaryDirectory() as tmp:
        sensors, seed = sample_seed()
        config = load_config(db_path=Path(tmp)/"sample.sqlite", sample_dir=Path(sensors.name)/"sample")
        config.db_path.write_bytes(seed)
        def reopen():
            nonlocal studio
            studio.close()
            studio = StudioService(StudioStore(config.db_path),config)
            return studio
        studio = StudioService(StudioStore(config.db_path),config)
        exercise(studio,"sample-scene-0002",reopen).close()
    if archive:
        with TemporaryDirectory() as tmp:
            ds = LocalDataset(archive,tmp)
            def reopen_real():
                config = ds.studio.config
                ds.studio.close()
                ds.studio = StudioService(StudioStore(config.db_path),config)
                return ds.studio
            for token in ds.cases:
                if not token.startswith("research-"):
                    exercise(ds.studio,token,reopen_real)
            ds.close()


if __name__=="__main__":
    test_point_boundaries()
    run_suite(*sys.argv[1:])
