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
    reference = {row["frame_index"]: as_anchor(row, case["scene_token"]) for row in json.loads(archive.read(prefix + "references/" + case["id"] + ".json"))}
    def evaluate(indices, queries):
        predicted = []
        for start, end in zip(indices, indices[1:]):
            between = [query for query in queries if start < query.frame_index < end]
            predicted.extend(predict_interpolation(reference[start], reference[end], between, method="hermite"))
        assert [box.frame_index for box in predicted] == [query.frame_index for query in queries]
        scores = [score_box_pair(box, reference[box.frame_index]) for box in predicted]
        return dict(n=len(scores), error_m=round(mean(score.xyz_err_m for score in scores),4),
                    iou=round(mean(score.iou_3d for score in scores),4),
                    passed=sum(score.iou_3d >= 0.95 for score in scores))
    start, end = left.frame_index, right.frame_index
    mid = (start + end) // 2
    common = [query for query in targets if query.frame_index != mid]
    assert all(reference[query.frame_index].sample_token == query.sample_token for query in targets)
    return dict(case=case["kind"], anchors=[start,mid,end],
                original=evaluate([start,end],common), midpoint=evaluate([start,mid,end],common))


with ZipFile(sys.argv[1]) as archive, tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "demo.sqlite3"
    path.write_bytes(archive.read("G05-EgoFlow-Research-Integrated/demo/demo_database/verified.sqlite3"))
    database = sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)
    database.row_factory = sqlite3.Row
    cases = json.loads(archive.read("G05-EgoFlow-Research-Integrated/demo/scenarios/catalog.json"))["cases"]
    results = [compare(archive, database, case) for case in cases if case["kind"] != "forward"]
    database.close()
    print(json.dumps(results, allow_nan=False, indent=2))
