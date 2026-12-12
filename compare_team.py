import json
import sqlite3
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from n1_02b.contract import TargetQuery, box_global_to_lidar, box_lidar_to_global
from n1_02b.curve import predict_interpolation
from n1_02b.independent_scorer import score_box_pair
from benchmark_utils import as_anchor
from n1_02b.store import StudioStore


def transform(box, frame, convert):
    center, rotation = convert(box.center_xyz, box.rotation_wxyz, frame.lidar_calib, frame.lidar_ego_pose)
    return replace(box, center_xyz=center, rotation_wxyz=rotation)


def compare(archive, database, case):
    prefix = "G05-EgoFlow-Research-Integrated/demo/scenarios/"
    rows = json.loads(archive.read(prefix + "anchors/" + case["id"] + ".json"))["anchors"]
    anchors = sorted([as_anchor(row, case["scene_token"]) for row in rows if row["frame_index"] in case["anchors"]], key=lambda box: box.frame_index)
    left, right = anchors
    frames = {row["frame_index"]: StudioStore._row_to_frame(row) for row in database.execute(
        "select * from frames where scene_token=?", (case["scene_token"],))}
    targets = [TargetQuery(left.scene_token, index, frames[index].sample_token, frames[index].timestamp_us, left.track_id)
               for index in range(left.frame_index + 1, right.frame_index)]
    local = [transform(box, frames[box.frame_index], box_global_to_lidar) for box in anchors]
    raw = predict_interpolation(*local, targets, method="linear")
    predictions = [
        [transform(box, frames[box.frame_index], box_lidar_to_global) for box in raw],
        predict_interpolation(*anchors, targets, method="linear"),
        predict_interpolation(*anchors, targets, method="hermite"),
    ]
    reference = {row["frame_index"]: as_anchor(row) for row in json.loads(archive.read(prefix + "references/" + case["id"] + ".json"))}
    assert all(reference[item.frame_index].sample_token == item.sample_token for item in targets)
    scores = [[score_box_pair(box, reference[box.frame_index]) for box in group] for group in predictions]
    return dict(case=case["kind"], frames=len(targets), method=predictions[2][0].method_used,
                error=[round(mean(score.xyz_err_m for score in group), 4) for group in scores],
                iou=[round(mean(score.iou_3d for score in group), 4) for group in scores])


with ZipFile(sys.argv[1]) as archive, tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "demo.sqlite3"
    path.write_bytes(archive.read("G05-EgoFlow-Research-Integrated/demo/demo_database/verified.sqlite3"))
    database = sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)
    database.row_factory = sqlite3.Row
    cases = json.loads(archive.read("G05-EgoFlow-Research-Integrated/demo/scenarios/catalog.json"))["cases"]
    results = [compare(archive, database, case) for case in cases if case["kind"] != "forward"]
    database.close()
    print(json.dumps(results, allow_nan=False, indent=2))
