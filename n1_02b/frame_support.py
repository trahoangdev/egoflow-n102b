from .nuscenes_mini import read_pcd_bin_xyz
from .quality import MIN_LIDAR_POINT_SUPPORT
from .contract import box_global_to_lidar
from .quality import count_points_in_lidar_box


def interpolation_support(frame, boxes, root):
    drafts = [box for box in boxes if box.source == "interpolated"]
    if not drafts:
        return
    try:
        points = read_pcd_bin_xyz(root / frame.lidar_filename, stride=1) if root else None
    except (OSError, ValueError):
        points = None
    for box in drafts:
        count = None
        if points is not None:
            center, rotation = box_global_to_lidar(box.center_xyz, box.rotation_wxyz, frame.lidar_calib, frame.lidar_ego_pose)
            count = count_points_in_lidar_box(points, center, box.size_wlh, rotation)
        yield {
            "track_id": box.track_id, "frame": frame.frame_index,
            "points": count, "anchors": list(box.source_anchors),
            "method": box.method_used, "review": box.review_state,
            "status": "missing" if count is None else "low" if count < MIN_LIDAR_POINT_SUPPORT else "observed",
        }


def prioritize_frames(support, boxes, frames):
    """Recommend inspection only. Use saved anchors, timestamps and returns, never GT."""
    from math import degrees, dist
    from .contract import yaw_from_quat, wrap_angle_rad

    times = {f.frame_index: f.timestamp_us / 1e6 for f in frames}
    by_track = {}
    for b in boxes:
        if b.source != "interpolated":
            by_track.setdefault(b.track_id, {})[b.frame_index] = b
    for track, rows in support.items():
        anchors = by_track.get(track, {})
        spans = {}
        for row in rows:
            row["reasons"] = [] if row["status"] == "observed" else [row["status"]]
            if len(row["anchors"]) == 2:
                spans.setdefault(tuple(row["anchors"]), []).append(row)
        speeds = {}
        for (a, b), group in sorted(spans.items()):
            if a not in anchors or b not in anchors or b <= a:
                continue
            left, right = anchors[a], anchors[b]
            distance = dist(left.center_xyz[:2], right.center_xyz[:2])
            angle = abs(degrees(wrap_angle_rad(yaw_from_quat(right.rotation_wxyz)
                                               - yaw_from_quat(left.rotation_wxyz))))
            reasons = []
            if angle >= 10 - 1e-6:
                reasons.append("turn")
            if b-a >= 4 and distance >= 0.5:
                reasons.append("moving_gap")
            dt = times[b] - times[a]
            if dt > 0:
                speed = speeds[b] = distance / dt
                if a in speeds and abs(speed - speeds[a]) >= 2:
                    reasons.append("speed_change")
            if reasons:
                middle = min(group, key=lambda r: (abs(2*r["frame"]-a-b), r["frame"]))
                middle["reasons"].extend(reasons)
                middle["yaw_delta_deg"] = round(angle, 1)
                middle["displacement_m"] = round(distance, 2)
        flagged = [r for r in rows if r["reasons"]]
        if flagged:
            best = max(flagged, key=lambda r: (len(r["reasons"]), r["status"] == "low", -r["frame"]))
            best["priority"] = True
