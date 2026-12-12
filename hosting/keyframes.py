import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(source):
    groups = defaultdict(Counter)
    seen = set()
    for row in csv.DictReader(source):
        identity = row["split"], row["track_id"]
        if identity in seen or row["curve_mode"] != "auto":
            raise ValueError("Duplicate track or unexpected interpolation mode")
        seen.add(identity)
        group = groups[row["split"], row["class_family"], row["motion_scenario"]]
        state = row["eligible"], row["has_passing_pair"]
        if state == ("False", ""):
            group["excluded"] += 1
        elif state == ("True", "False"):
            group["failed"] += 1
        elif state == ("True", "True"):
            gap = int(row["right_frame"]) - int(row["left_frame"])
            if gap < 2 or gap != int(row["intermediate_frame_count"]) + 1 or not 0.95 <= float(row["min_iou_3d"]) <= 1:
                raise ValueError("Invalid passing interval")
            group[str(gap)] += 1
        else:
            raise ValueError("Invalid evaluation status")
    return [[*keys, counts] for keys, counts in sorted(groups.items())]


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as source:
        summary = summarize(source)
    destination = Path(__file__).resolve().parents[1] / "n1_02b/web/home/keyframes.json"
    destination.write_text(json.dumps(summary, separators=(",", ":")) + "\n")
