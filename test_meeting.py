from hosting.api.studio import run
from n1_02b.frame_support import interpolation_support
from types import SimpleNamespace

path = "/api/scenes/sample-scene-0002"
history = []


def send(suffix="", **body):
    command = ["POST" if body else "GET", path + suffix, body]
    result = run({"history": history, "command": command})
    if body:
        history.append(command)
    return result


revision = send("/workflow", action="claim", base_revision=1)["revision"]
for index in (0, 4):
    revision = send("/boxes", frame_index=index, base_revision=revision, track_id="demo-vehicle",
                    class_name="car", frame="global", center_xyz=[20 + 1.5 * index, 0, .85],
                    size_wlh=[1.9, 4.6, 1.7], yaw_deg=0)["revision"]
rows = send()["interpolation_qc"]["demo-vehicle"]
print(rows)
if __name__ == "__main__":
    import json
    from pathlib import Path
    Path("sample-qc.json").write_text(json.dumps(dict(scene="sample-scene-0002",revision=revision,track="demo-vehicle",rows=rows)))
assert [row["frame"] for row in rows] == [1, 2, 3]
assert all(row["points"] is not None for row in rows)
revision = send("/tracks/op", op="confirm_keyframe", track_id="demo-vehicle", frame_index=2, base_revision=revision)["revision"]
updated = send()["interpolation_qc"]["demo-vehicle"]
assert [row["frame"] for row in updated] == [1, 3]
send("/undo", base_revision=revision)
assert send()["interpolation_qc"]["demo-vehicle"] == rows
box = SimpleNamespace(source="interpolated", track_id="demo", source_anchors=[0, 2], method_used="linear", review_state="draft")
assert next(interpolation_support(SimpleNamespace(frame_index=1), [box], None))["points"] is None
print("Frame support, confirm, undo and missing data OK")
